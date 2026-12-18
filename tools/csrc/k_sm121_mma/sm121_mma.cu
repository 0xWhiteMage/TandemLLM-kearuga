
    #include <torch/extension.h>
    #include <cuda_runtime.h>
    #include <cuda_fp16.h>
    #include <cuda_bf16.h>
    #include <cuda_fp8.h>
    #include <c10/cuda/CUDAStream.h>
    #include <cmath>
    #include <cstdint>

    // =========================================================================
    // Low-level SM121a PTX helpers
    // =========================================================================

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

    __device__ __forceinline__ void mma_mxfp8_m16n8k32(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1,
        uint32_t sfa, uint32_t sfb
    ) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
        );
    #endif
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

    __device__ __forceinline__ void ldmatrix_x4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
    ) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
            : "r"(smem_addr)
        );
    #endif
    }

    __device__ __forceinline__ void ldmatrix_x4_trans(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
    ) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
            : "r"(smem_addr)
        );
    #endif
    }

    __device__ __forceinline__ void cp_async_16_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
        uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
        int src_size = pred ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(smem), "l"(gmem_ptr), "r"(src_size));
    }

    __device__ __forceinline__ void cp_async_8_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
        uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
        int src_size = pred ? 8 : 0;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                     :: "r"(smem), "l"(gmem_ptr), "r"(src_size));
    }

    __device__ __forceinline__ void cp_async_4_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
        uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
        int src_size = pred ? 4 : 0;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                     :: "r"(smem), "l"(gmem_ptr), "r"(src_size));
    }

    __device__ __forceinline__ void cp_async_commit() {
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    template <int N>
    __device__ __forceinline__ void cp_async_wait() {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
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

    __device__ __forceinline__ float softcap_swiglu_f32(float gf, float uf, float gate_cap, float up_cap) {
        float gp = (gate_cap > 0.0f) ? (tanhf(gf / gate_cap) * gate_cap) : gf;
        float sig = 1.0f / (1.0f + expf(-gf));
        float up = (up_cap > 0.0f) ? (tanhf(uf / up_cap) * up_cap) : uf;
        return gp * sig * up;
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

    __device__ __forceinline__ uint2 ld_cs_u2(const void* ptr) {
        uint2 r;
        asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                     : "=r"(r.x), "=r"(r.y) : "l"(ptr));
        return r;
    }

    __device__ __forceinline__ uint16_t ld_cs_u16(const void* ptr) {
        uint16_t r;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(r) : "l"(ptr));
        return r;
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

    __global__ void build_active_ex_kernel(
        const int32_t* __restrict__ ex_cnt,
        int32_t* __restrict__ active_ex,
        int32_t* __restrict__ active_n,
        int E
    ) {
        if (threadIdx.x == 0) {
            int n = 0;
            for (int e = 0; e < E; ++e) {
                if (ex_cnt[e] > 16) active_ex[n++] = e;
            }
            for (int e = 0; e < E; ++e) {
                int c = ex_cnt[e];
                if (c > 8 && c <= 16) active_ex[n++] = e;
            }
            for (int e = 0; e < E; ++e) {
                int c = ex_cnt[e];
                if (c > 0 && c <= 8) active_ex[n++] = e;
            }
            active_n[0] = n;
        }
    }

    __global__ void build_active_ex_split_kernel(
        const int32_t* __restrict__ ex_cnt,
        int32_t* __restrict__ small_ex,
        int32_t* __restrict__ small_n,
        int32_t* __restrict__ big_ex,
        int32_t* __restrict__ big_n,
        int E, int split_thr
    ) {
        if (threadIdx.x == 0) {
            int ns = 0, nb = 0;
            for (int e = 0; e < E; ++e) {
                int c = ex_cnt[e];
                if (c > 0) {
                    if (c <= split_thr) small_ex[ns++] = e;
                    else big_ex[nb++] = e;
                }
            }
            small_n[0] = ns;
            big_n[0] = nb;
        }
    }

    // 128-byte-row 0-bank-conflict XOR swizzle: swizzle 16-byte chunk index by (row & 7)
    __device__ __forceinline__ int swiz128(int r, int c) {
        return c ^ ((r & 7) << 4);
    }

    // CUTLASS Sm1xxBlkScaledConfig 128x4 swizzled scale offset inside an expert's scale block
    __device__ __forceinline__ size_t cutlass_sf_off(int r, int g, int sf_k) {
        size_t tile_idx = (size_t)(r >> 7) * (sf_k >> 2) + (g >> 2);
        size_t in_tile = (size_t)(r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3);
        return tile_idx * 512 + in_tile;
    }

    // =========================================================================
    // 1. Dynamic Activation Quantization (per-row for decode, global-scale for FI prefill)
    // =========================================================================

    __global__ void quant_nvfp4_rows_kernel(
        const __nv_bfloat16* __restrict__ x,  // [M, K]
        uint8_t* __restrict__ q_out,          // [M, K/2]
        uint8_t* __restrict__ sf_out,         // [M, K/16]
        float* __restrict__ row_scale,        // [M]
        int K
    ) {
        int row = blockIdx.x;
        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int ng = K >> 4;
        const __nv_bfloat16* xr = x + (size_t)row * K;

        float local_max = 0.0f;
        for (int g = tid; g < ng; g += blockDim.x) {
            const uint4 u0 = *reinterpret_cast<const uint4*>(xr + g * 16);
            const uint4 u1 = *reinterpret_cast<const uint4*>(xr + g * 16 + 8);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(p0[j]);
                float2 f1 = __bfloat1622float2(p1[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                local_max = fmaxf(local_max, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            }
        }
        local_max = warp_max32(local_max);
        __shared__ float sh_max[8];
        if (lane == 0) sh_max[warp] = local_max;
        __syncthreads();
        if (tid == 0) {
            float m = 0.0f;
            int nw = blockDim.x >> 5;
            for (int w = 0; w < nw; ++w) m = fmaxf(m, sh_max[w]);
            float rs = (m > 0.0f) ? (m / (448.0f * 6.0f)) : 1.0f;
            sh_max[0] = rs;
            row_scale[row] = rs;
        }
        __syncthreads();
        float rs = sh_max[0];
        float inv_rs = 1.0f / rs;

        uint8_t* qr = q_out + (size_t)row * (K >> 1);
        uint8_t* sfr = sf_out + (size_t)row * ng;

        for (int g = tid; g < ng; g += blockDim.x) {
            const uint4 u0 = *reinterpret_cast<const uint4*>(xr + g * 16);
            const uint4 u1 = *reinterpret_cast<const uint4*>(xr + g * 16 + 8);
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
            float raw_sf6 = (gmax * (1.0f / 6.0f)) * inv_rs;
            uint8_t sf_b = encode_e4m3_pos(fminf(raw_sf6, 448.0f));
            float sf_dec = decode_e4m3(sf_b);
            float eff6 = sf_dec * rs;
            float inv_eff = (eff6 > 0.0f) ? (1.0f / eff6) : 0.0f;
            uint8_t pk[8];
            float mae6 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t b = quant_e2m1x2(v[2 * j] * inv_eff, v[2 * j + 1] * inv_eff);
                pk[j] = b;
                float2 d = decode_e2m1x2_f32(b);
                mae6 += fabsf(v[2 * j] - d.x * eff6) + fabsf(v[2 * j + 1] - d.y * eff6);
            }
            // Four-Over-Six MAE scale selection (matches Blackfrost Inkling-2 required_activation_quantization)
            float raw_sf4 = (gmax * 0.25f) * inv_rs;
            if (gmax > 0.0f && raw_sf4 <= 448.0f) {
                uint8_t sf4_b = encode_e4m3_pos(raw_sf4);
                float eff4 = decode_e4m3(sf4_b) * rs;
                if (eff4 > 0.0f) {
                    float inv4 = 1.0f / eff4;
                    uint8_t pk4[8];
                    float mae4 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint8_t b = quant_e2m1x2(v[2 * j] * inv4, v[2 * j + 1] * inv4);
                        pk4[j] = b;
                        float2 d = decode_e2m1x2_f32(b);
                        mae4 += fabsf(v[2 * j] - d.x * eff4) + fabsf(v[2 * j + 1] - d.y * eff4);
                    }
                    if (mae4 < mae6) {
                        sf_b = sf4_b;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) pk[j] = pk4[j];
                    }
                }
            }
            sfr[g] = sf_b;
            *reinterpret_cast<uint2*>(qr + g * 8) = *reinterpret_cast<const uint2*>(pk);
        }
    }

    // 1-launch fused per-row FP8 E4M3 quantization for DFlash2 `_FP8ChannelLinear` (replaces 5 PyTorch ops!)
    __global__ void quant_fp8_rows_kernel(
        const __nv_bfloat16* __restrict__ x,   // [M, K]
        uint8_t* __restrict__ q_out,           // [M, K] (viewed as float8_e4m3fn)
        float* __restrict__ sx_out,            // [M]
        int K
    ) {
        int row = blockIdx.x;
        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int n_vec = K >> 3;  // 8 bf16 per uint4
        const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)row * K);
        float lmax = 0.0f;
        for (int i = tid; i < n_vec; i += blockDim.x) {
            uint4 u = xv[i];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                lmax = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        lmax = warp_max32(lmax);
        __shared__ float sh_m[8];
        if (lane == 0) sh_m[warp] = lmax;
        __syncthreads();
        if (tid == 0) {
            float m = 0.0f;
            int nw = blockDim.x >> 5;
            for (int w = 0; w < nw; ++w) m = fmaxf(m, sh_m[w]);
            float sx = fmaxf(m, 1e-12f) * (1.0f / 448.0f);
            sh_m[0] = 1.0f / sx;
            sx_out[row] = sx;
        }
        __syncthreads();
        float inv_sx = sh_m[0];
        uint2* qv = reinterpret_cast<uint2*>(q_out + (size_t)row * K);
        for (int i = tid; i < n_vec; i += blockDim.x) {
            uint4 u = xv[i];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            uint16_t pk[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                pk[j] = quant_e4m3x2(f.x * inv_sx, f.y * inv_sx);
            }
            qv[i] = *reinterpret_cast<const uint2*>(pk);
        }
    }

    // Fast single-pass uint4 vectorized max-abs over BF16 tensor -> writes amax_buf[0] (pre-zeroed uint32)
    __global__ void abs_amax_bf16_kernel(
        const __nv_bfloat16* __restrict__ x,
        uint32_t* __restrict__ amax_bits,
        size_t n_vec
    ) {
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        size_t stride = (size_t)gridDim.x * blockDim.x;
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        float lmax = 0.0f;
        for (size_t i = idx; i < n_vec; i += stride) {
            uint4 u = xv[i];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                lmax = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        lmax = warp_max32(lmax);
        __shared__ float sh_m[8];
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        if (lane == 0) sh_m[warp] = lmax;
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = 0.0f;
            int nw = blockDim.x >> 5;
            for (int w = 0; w < nw; ++w) m = fmaxf(m, sh_m[w]);
            if (m > 0.0f) atomicMax(amax_bits, __float_as_uint(m));
        }
    }

    // Coalesced 4-threads-per-group NVFP4 quantize using amax_bits[0] -> gs = (448*6) / max(amax, 1e-6)
    __global__ void quant_nvfp4_global_rows_kernel(
        const __nv_bfloat16* __restrict__ x,   // [M, K]
        const float* __restrict__ amax_ptr,    // [1] = max_abs (written as float bits by abs_amax_bf16_kernel)
        uint8_t* __restrict__ q_out,           // [M, K/2]
        uint8_t* __restrict__ sf_out,          // [M, K/16]
        int K
    ) {
        int row = blockIdx.x;
        int tid = threadIdx.x;
        int ng = K >> 4;
        int n_thr = ((ng * 4 + 31) & ~31);
        float amax = fmaxf(amax_ptr[0], 1e-6f);
        float gs = (448.0f * 6.0f) / amax;
        const __nv_bfloat16* xr = x + (size_t)row * K;
        uint8_t* qr = q_out + (size_t)row * (K >> 1);
        uint8_t* sfr = sf_out + (size_t)row * ng;

        for (int t = tid; t < n_thr; t += blockDim.x) {
            int g = t >> 2;
            int sub = t & 3;
            float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f, lmax = 0.f;
            if (g < ng) {
                uint2 u = *reinterpret_cast<const uint2*>(xr + g * 16 + sub * 4);
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
                float2 f0 = __bfloat1622float2(p[0]);
                float2 f1 = __bfloat1622float2(p[1]);
                v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
                lmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            }
            float gmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 1));
            gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 2));
            if (g < ng) {
                float raw_sf = (gmax / 6.0f) * gs;
                uint8_t sf_b = encode_e4m3_pos(fminf(raw_sf, 448.0f));
                float sf_dec = decode_e4m3(sf_b);
                float inv_eff = (sf_dec > 0.0f) ? (gs / sf_dec) : 0.0f;
                if (sub == 0) sfr[g] = sf_b;
                uint16_t pk2 = static_cast<uint16_t>(quant_e2m1x2(v0 * inv_eff, v1 * inv_eff)) |
                               (static_cast<uint16_t>(quant_e2m1x2(v2 * inv_eff, v3 * inv_eff)) << 8);
                *reinterpret_cast<uint16_t*>(qr + g * 8 + sub * 2) = pk2;
            }
        }
    }

    __global__ void quant_mxfp8_rows_kernel(
        const __nv_bfloat16* __restrict__ x,  // [M, K]
        uint8_t* __restrict__ q_out,          // [M, K]
        uint8_t* __restrict__ sf_out,         // [M, K/32]
        int K
    ) {
        int row = blockIdx.x;
        int nb = K >> 5;
        const __nv_bfloat16* xr = x + (size_t)row * K;
        uint8_t* qr = q_out + (size_t)row * K;
        uint8_t* sfr = sf_out + (size_t)row * nb;

        for (int b = threadIdx.x; b < nb; b += blockDim.x) {
            float v[32];
            float gmax = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 u = *reinterpret_cast<const uint4*>(xr + b * 32 + c * 8);
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(p[j]);
                    v[c * 8 + 2 * j] = f.x;
                    v[c * 8 + 2 * j + 1] = f.y;
                    gmax = fmaxf(gmax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
            uint8_t u_exp;
            float inv_sc;
            if (gmax == 0.0f) {
                u_exp = 0;
                inv_sc = 0.0f;
            } else {
                float need = gmax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(need);
                int exp_unbiased = ((int)((bits >> 23) & 0xFFu)) - 127;
                if ((bits & 0x7FFFFFu) != 0u) exp_unbiased += 1;
                int biased = exp_unbiased + 127;
                if (biased < 1) biased = 1;
                if (biased > 254) biased = 254;
                u_exp = static_cast<uint8_t>(biased);
                float sc = __uint_as_float(static_cast<uint32_t>(biased) << 23);
                inv_sc = 1.0f / sc;
            }
            sfr[b] = u_exp;
            uint16_t pk[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                pk[j] = quant_e4m3x2(v[2 * j] * inv_sc, v[2 * j + 1] * inv_sc);
            }
            uint4* dst = reinterpret_cast<uint4*>(qr + b * 32);
            dst[0] = *reinterpret_cast<const uint4*>(&pk[0]);
            dst[1] = *reinterpret_cast<const uint4*>(&pk[8]);
        }
    }

    // =========================================================================
    // 2. Sort-Free FlashInfer NVFP4 Group-GEMM Glue Kernels (ZERO CPU sync!)
    // =========================================================================

    __global__ void fi_count_assign_kernel(
        const int32_t* __restrict__ topk_idx,  // [N_pairs]
        int32_t* __restrict__ counts,          // [E] (pre-zeroed)
        int32_t* __restrict__ pos_in_ex,       // [N_pairs]
        int N_pairs, int E
    ) {
        int ms = blockIdx.x * blockDim.x + threadIdx.x;
        if (ms >= N_pairs) return;
        int ex = topk_idx[ms];
        if (ex >= 0 && ex < E) {
            pos_in_ex[ms] = atomicAdd(&counts[ex], 1);
        } else {
            pos_in_ex[ms] = -1;
        }
    }

    __global__ void fi_build_padded_layout_kernel(
        const int32_t* __restrict__ counts,    // [E]
        const float* __restrict__ w13_outer,   // [E] or [1]
        const float* __restrict__ w2_outer,    // [E] or [1]
        const float* __restrict__ amax_ptr,    // [1] = max_abs of x
        float gs_act,
        int o13_stride, int o2_stride,
        int32_t* __restrict__ m_indptr,        // [E + 1]
        int32_t* __restrict__ sf_m_offset,     // [E]
        float* __restrict__ alpha13,           // [E]
        float* __restrict__ alpha2,            // [E]
        int E
    ) {
        if (threadIdx.x == 0) {
            int acc = 0;
            float inv_gs_x = fmaxf(amax_ptr[0], 1e-6f) / (448.0f * 6.0f);
            float inv_gs_act = 1.0f / gs_act;
            m_indptr[0] = 0;
            for (int e = 0; e < E; ++e) {
                sf_m_offset[e] = ((acc + e * 127) / 128) * 128;
                int c = counts[e];
                int padded = (c + 3) & ~3;
                acc += padded;
                m_indptr[e + 1] = acc;
                alpha13[e] = w13_outer[e * o13_stride] * inv_gs_x;
                alpha2[e]  = w2_outer[e * o2_stride] * inv_gs_act;
            }
        }
    }

    // Sort-free MXFP8 tile builder: prefix sum expert offsets + emit BM=64 tiles directly!
    __global__ void mx_build_tiles_kernel(
        const int32_t* __restrict__ counts,    // [E]
        int32_t* __restrict__ offs,            // [E]
        int32_t* __restrict__ tile_ex,         // [MAX_TILES]
        int32_t* __restrict__ tile_m0,         // [MAX_TILES]
        int32_t* __restrict__ tile_m1,         // [MAX_TILES]
        int E, int BM, int MAX_TILES
    ) {
        if (threadIdx.x == 0) {
            int acc = 0;
            int t = 0;
            for (int e = 0; e < E; ++e) {
                offs[e] = acc;
                int c = counts[e];
                for (int lo = 0; lo < c; lo += BM) {
                    if (t < MAX_TILES) {
                        tile_ex[t] = e;
                        tile_m0[t] = acc + lo;
                        int hi = lo + BM;
                        if (hi > c) hi = c;
                        tile_m1[t] = acc + hi;
                    }
                    ++t;
                }
                acc += c;
            }
            for (; t < MAX_TILES; ++t) {
                tile_ex[t] = -1;
                tile_m0[t] = 0;
                tile_m1[t] = 0;
            }
        }
    }

    __global__ void mx_scatter_tok_kernel(
        const int32_t* __restrict__ topk_idx,  // [N_pairs]
        const int32_t* __restrict__ pos_in_ex, // [N_pairs]
        const int32_t* __restrict__ offs,      // [E]
        int32_t* __restrict__ tok_s,           // [N_pairs]
        int32_t* __restrict__ pair_to_dst,     // [N_pairs]
        int N_pairs, int K_top, int E
    ) {
        int ms = blockIdx.x * blockDim.x + threadIdx.x;
        if (ms >= N_pairs) return;
        int ex = topk_idx[ms];
        if (ex >= 0 && ex < E) {
            int dst = offs[ex] + pos_in_ex[ms];
            tok_s[dst] = ms / K_top;
            pair_to_dst[ms] = dst;
        } else {
            pair_to_dst[ms] = -1;
        }
    }

    // Scatter quantized x_q0 [M, K/2] & x_sf0 [M, K/16] into padded FlashInfer layout + swizzled SFA!
    // 4 pairs per 128-thread block -> 1 warp (32 threads) per pair = 100% coalesced 512B uint4 copies!
    __global__ void fi_scatter_nvfp4_swizzled_kernel(
        const uint8_t* __restrict__ x_q0,       // [M, K/2]
        const uint8_t* __restrict__ x_sf0,      // [M, K/16]
        const int32_t* __restrict__ topk_idx,   // [N_pairs]
        const int32_t* __restrict__ pos_in_ex,  // [N_pairs]
        const int32_t* __restrict__ m_indptr,   // [E + 1]
        const int32_t* __restrict__ sf_m_offset,// [E]
        uint8_t* __restrict__ a_fp4,            // [cum_m_cap, K/2]
        uint8_t* __restrict__ a_sf_swiz,        // [cum_m_sf * (K/16)]
        int32_t* __restrict__ pair_to_dst,      // [N_pairs]
        int32_t* __restrict__ dst_ex_pos,       // [cum_m_cap] -> (ex << 16) | pos
        int N_pairs, int K_top, int E, int K
    ) {
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int ms = blockIdx.x * 4 + warp;
        if (ms >= N_pairs) return;
        int ex = topk_idx[ms];
        if (ex < 0 || ex >= E) {
            if (lane == 0) pair_to_dst[ms] = -1;
            return;
        }
        int pos = pos_in_ex[ms];
        int dst = m_indptr[ex] + pos;
        int tok = ms / K_top;
        if (lane == 0) {
            pair_to_dst[ms] = dst;
            dst_ex_pos[dst] = (ex << 16) | pos;
        }

        int k_vec = K >> 5;  // (K/2) / 16 = number of uint4 per row
        const uint4* src_q = reinterpret_cast<const uint4*>(x_q0 + (size_t)tok * (K >> 1));
        uint4* dst_q = reinterpret_cast<uint4*>(a_fp4 + (size_t)dst * (K >> 1));
        for (int i = lane; i < k_vec; i += 32) {
            dst_q[i] = src_q[i];
        }

        int sf_k = K >> 4;
        const uint8_t* src_sf = x_sf0 + (size_t)tok * sf_k;
        size_t sf_base = (size_t)sf_m_offset[ex] * sf_k;
        for (int g = lane; g < sf_k; g += 32) {
            a_sf_swiz[sf_base + cutlass_sf_off(pos, g, sf_k)] = src_sf[g];
        }
    }

    // Zero the <= 3 padding rows per expert in a_fp4 / a_sf_swiz and mark dst_ex_pos = -1!
    __global__ void fi_zero_pad_rows_kernel(
        const int32_t* __restrict__ counts,
        const int32_t* __restrict__ m_indptr,
        const int32_t* __restrict__ sf_m_offset,
        uint8_t* __restrict__ a_fp4,
        uint8_t* __restrict__ a_sf_swiz,
        int32_t* __restrict__ dst_ex_pos,
        int E, int K
    ) {
        int ex = blockIdx.x;
        int c = counts[ex];
        int padded = (c + 3) & ~3;
        if (c == padded) return;
        int base = m_indptr[ex];
        int k_vec = K >> 5;
        int sf_k = K >> 4;
        size_t sf_base = (size_t)sf_m_offset[ex] * sf_k;
        int tid = threadIdx.x;
        for (int r = c; r < padded; ++r) {
            int dst = base + r;
            if (tid == 0) dst_ex_pos[dst] = -1;
            uint4* dst_q = reinterpret_cast<uint4*>(a_fp4 + (size_t)dst * (K >> 1));
            for (int i = tid; i < k_vec; i += blockDim.x) dst_q[i] = make_uint4(0, 0, 0, 0);
            for (int g = tid; g < sf_k; g += blockDim.x) a_sf_swiz[sf_base + cutlass_sf_off(r, g, sf_k)] = 0;
        }
    }

    // Fused Softcapped SwiGLU + NVFP4 Quantize directly into CUTLASS swizzled SFA for FC2!
    // 4 threads per 16-element NVFP4 group -> 100% coalesced 128-bit (uint4) loads on INTERLEAVED=true!
    template <bool INTERLEAVED>
    __global__ void fi_swiglu_quant_nvfp4_swizzled_kernel(
        const __nv_bfloat16* __restrict__ gu,     // [cum_m_cap, 2*I]
        const int32_t* __restrict__ m_indptr,     // [E + 1]
        const int32_t* __restrict__ sf_m_offset,  // [E]
        const int32_t* __restrict__ dst_ex_pos,   // [cum_m_cap]
        uint8_t* __restrict__ act_fp4,            // [cum_m_cap, I/2]
        uint8_t* __restrict__ act_sf_swiz,        // [cum_m_sf * (I/16)]
        int E, int I, float gs_act, float gate_cap, float up_cap
    ) {
        int dst = blockIdx.x;
        int cum_m = m_indptr[E];
        if (dst >= cum_m) return;
        int ep = dst_ex_pos[dst];
        int tid = threadIdx.x;
        int ng = I >> 4;
        int n_thr = ((ng * 4 + 31) & ~31);

        uint8_t* qr = act_fp4 + (size_t)dst * (I >> 1);
        if (ep < 0) {
            int n_u16 = I >> 2;  // (I/2) / 2
            for (int t = tid; t < n_u16; t += blockDim.x) {
                *reinterpret_cast<uint16_t*>(qr + t * 2) = 0;
            }
            return;
        }
        int ex = ep >> 16;
        int pos = ep & 0xFFFF;
        const __nv_bfloat16* row = gu + (size_t)dst * (2 * I);
        size_t sf_base = (size_t)sf_m_offset[ex] * ng;

        for (int t = tid; t < n_thr; t += blockDim.x) {
            int g = t >> 2;
            int sub = t & 3;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, lmax = 0.f;
            if (g < ng) {
                if constexpr (INTERLEAVED) {
                    // 4 (gate, up) pairs = 8 bf16 = 16 bytes coalesced per thread -> 512B/warp!
                    uint4 u = *reinterpret_cast<const uint4*>(row + g * 32 + sub * 8);
                    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
                    float2 f0 = __bfloat1622float2(p[0]);
                    float2 f1 = __bfloat1622float2(p[1]);
                    float2 f2 = __bfloat1622float2(p[2]);
                    float2 f3 = __bfloat1622float2(p[3]);
                    a0 = softcap_swiglu_f32(f0.x, f0.y, gate_cap, up_cap);
                    a1 = softcap_swiglu_f32(f1.x, f1.y, gate_cap, up_cap);
                    a2 = softcap_swiglu_f32(f2.x, f2.y, gate_cap, up_cap);
                    a3 = softcap_swiglu_f32(f3.x, f3.y, gate_cap, up_cap);
                } else {
                    uint2 ug = *reinterpret_cast<const uint2*>(row + g * 16 + sub * 4);
                    uint2 uu = *reinterpret_cast<const uint2*>(row + I + g * 16 + sub * 4);
                    const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&ug);
                    const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&uu);
                    float2 fg0 = __bfloat1622float2(pg[0]), fu0 = __bfloat1622float2(pu[0]);
                    float2 fg1 = __bfloat1622float2(pg[1]), fu1 = __bfloat1622float2(pu[1]);
                    a0 = softcap_swiglu_f32(fg0.x, fu0.x, gate_cap, up_cap);
                    a1 = softcap_swiglu_f32(fg0.y, fu0.y, gate_cap, up_cap);
                    a2 = softcap_swiglu_f32(fg1.x, fu1.x, gate_cap, up_cap);
                    a3 = softcap_swiglu_f32(fg1.y, fu1.y, gate_cap, up_cap);
                }
                lmax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
            }
            float gmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 1));
            gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 2));
            if (g < ng) {
                float raw_sf = (gmax / 6.0f) * gs_act;
                uint8_t sf_b = encode_e4m3_pos(fminf(raw_sf, 448.0f));
                float sf_dec = decode_e4m3(sf_b);
                float inv_eff = (sf_dec > 0.0f) ? (gs_act / sf_dec) : 0.0f;
                if (sub == 0) act_sf_swiz[sf_base + cutlass_sf_off(pos, g, ng)] = sf_b;
                uint16_t pk2 = static_cast<uint16_t>(quant_e2m1x2(a0 * inv_eff, a1 * inv_eff)) |
                               (static_cast<uint16_t>(quant_e2m1x2(a2 * inv_eff, a3 * inv_eff)) << 8);
                *reinterpret_cast<uint16_t*>(qr + g * 8 + sub * 2) = pk2;
            }
        }
    }

    // Coalesced 128-bit (uint4 = 8 BF16) gather-reduce (1 block per token, ZERO atomicAdds!)
    __global__ void fi_gather_reduce_bf16_kernel(
        const __nv_bfloat16* __restrict__ down,    // [cum_m_cap, H]
        const int32_t* __restrict__ pair_to_dst,   // [M * K_top]
        const float* __restrict__ topk_w,          // [M * K_top]
        __nv_bfloat16* __restrict__ out,           // [M, H]
        int H, int K_top
    ) {
        int m = blockIdx.x;
        int tid = threadIdx.x;
        __shared__ int32_t sh_dst[16];
        __shared__ float sh_w[16];
        if (tid < K_top) {
            sh_dst[tid] = pair_to_dst[m * K_top + tid];
            sh_w[tid] = topk_w[m * K_top + tid];
        }
        __syncthreads();

        int n_vec = H >> 3;  // H / 8 uint4s
        for (int v = tid; v < n_vec; v += blockDim.x) {
            int h = v << 3;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
            #pragma unroll 8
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
            __nv_bfloat162 ob[4] = {
                __float22bfloat162_rn(make_float2(s0, s1)),
                __float22bfloat162_rn(make_float2(s2, s3)),
                __float22bfloat162_rn(make_float2(s4, s5)),
                __float22bfloat162_rn(make_float2(s6, s7)),
            };
            *reinterpret_cast<uint4*>(out + (size_t)m * H + h) = *reinterpret_cast<const uint4*>(ob);
        }
    }

    // =========================================================================
    // 3. SM121a NVFP4 MoE Decode (M <= 64): 3-stage cp.async, 0-bank-conflict [80] stride!
    // =========================================================================

    template <bool INTERLEAVED>
    __global__ void nvfp4_moe_fc1_decode_sm121_kernel(
        const uint8_t* __restrict__ x_q,
        const uint8_t* __restrict__ x_sf,
        const float* __restrict__ x_rs,
        const int32_t* __restrict__ ex_cnt,
        const int32_t* __restrict__ ex_tok,
        const int32_t* __restrict__ ex_ms,
        const uint8_t* __restrict__ w13,
        const uint8_t* __restrict__ w13_sf,
        const float* __restrict__ w13_outer,
        int w13_outer_stride,
        __nv_bfloat16* __restrict__ act_out,
        int I, int K, int CAP, float gate_cap, float up_cap
    ) {
        int ex = blockIdx.y;
        int cnt = ex_cnt[ex];
        if (cnt == 0) return;
        int i0 = blockIdx.x * 64;
        if (i0 >= I) return;

        int tid = threadIdx.x;  // 0..255 (8 warps)
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;

        // 3 stages x (16*80 + 64*80 + 64*80 + scales) = 37.6 KB < 48 KB -> 2 blocks/SM, 0 bank conflicts!
        __shared__ __align__(128) uint8_t smA[3][16][80];
        __shared__ __align__(128) uint8_t smBg[3][64][80];
        __shared__ __align__(128) uint8_t smBu[3][64][80];
        __shared__ __align__(128) uint8_t smSFA[3][16][8];
        __shared__ __align__(128) uint8_t smSFBg[3][64][8];
        __shared__ __align__(128) uint8_t smSFBu[3][64][8];
        __shared__ int32_t sh_tok[16];
        __shared__ int32_t sh_ms[16];
        __shared__ float sh_rs[16];

        int k_bytes = K >> 1;
        int k_sf = K >> 4;
        int n_steps = K >> 7;
        size_t w_ex_off = (size_t)ex * (2 * I) * k_bytes;
        size_t sf_ex_off = (size_t)ex * (2 * I) * k_sf;
        float outer = w13_outer[ex * w13_outer_stride];

        for (int base = 0; base < cnt; base += 16) {
            int n_c = cnt - base;
            if (n_c > 16) n_c = 16;
            if (tid < 16) {
                if (tid < n_c) {
                    int tok = ex_tok[(size_t)ex * CAP + base + tid];
                    sh_tok[tid] = tok;
                    sh_ms[tid] = ex_ms[(size_t)ex * CAP + base + tid];
                    sh_rs[tid] = x_rs[tok] * outer;
                } else {
                    sh_tok[tid] = -1; sh_ms[tid] = -1; sh_rs[tid] = 0.0f;
                }
            }
            __syncthreads();

            auto issue_load = [&](int st, int k0) {
                int kb = k0 >> 1;
                int ksf = k0 >> 4;
                if (tid < 64) {
                    int r = tid >> 2;
                    int c = (tid & 3) << 4;
                    int tok = sh_tok[r];
                    cp_async_16_z(&smA[st][r][c], x_q + (size_t)(tok >= 0 ? tok : 0) * k_bytes + kb + c, tok >= 0);
                }
                {
                    int r = tid >> 2;
                    int c = (tid & 3) << 4;
                    int col = i0 + r;
                    bool ok = (col < I);
                    int row_g = INTERLEAVED ? (2 * col) : col;
                    int row_u = INTERLEAVED ? (2 * col + 1) : (I + col);
                    cp_async_16_z(&smBg[st][r][c], w13 + w_ex_off + (size_t)(ok ? row_g : 0) * k_bytes + kb + c, ok);
                    cp_async_16_z(&smBu[st][r][c], w13 + w_ex_off + (size_t)(ok ? row_u : 0) * k_bytes + kb + c, ok);
                }
                if (tid < 16) {
                    int tok = sh_tok[tid];
                    cp_async_8_z(&smSFA[st][tid][0], x_sf + (size_t)(tok >= 0 ? tok : 0) * k_sf + ksf, tok >= 0);
                } else if (tid < 80) {
                    int r = tid - 16;
                    int col = i0 + r;
                    bool ok = (col < I);
                    int row_g = INTERLEAVED ? (2 * col) : col;
                    cp_async_8_z(&smSFBg[st][r][0], w13_sf + sf_ex_off + (size_t)(ok ? row_g : 0) * k_sf + ksf, ok);
                } else if (tid < 144) {
                    int r = tid - 80;
                    int col = i0 + r;
                    bool ok = (col < I);
                    int row_u = INTERLEAVED ? (2 * col + 1) : (I + col);
                    cp_async_8_z(&smSFBu[st][r][0], w13_sf + sf_ex_off + (size_t)(ok ? row_u : 0) * k_sf + ksf, ok);
                }
                cp_async_commit();
            };

            if (n_steps > 0) issue_load(0, 0);
            if (n_steps > 1) issue_load(1, 128);

            float ag0 = 0.f, ag1 = 0.f, ag2 = 0.f, ag3 = 0.f;
            float au0 = 0.f, au1 = 0.f, au2 = 0.f, au3 = 0.f;

            for (int step = 0; step < n_steps; ++step) {
                int cur = step % 3;
                if (step + 2 < n_steps) {
                    issue_load((step + 2) % 3, (step + 2) << 7);
                    cp_async_wait<2>();
                } else if (step + 1 < n_steps) {
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();

                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int kb = ks * 32;
                    int ksf = ks * 4;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][group][kb + t4 * 4]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][group + 8][kb + t4 * 4]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][group][kb + 16 + t4 * 4]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][group + 8][kb + 16 + t4 * 4]);
                    uint32_t sfa = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][group][ksf])
                                 : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][group + 8][ksf]) : 0u);

                    int c = warp * 8 + group;
                    uint32_t bg0 = *reinterpret_cast<const uint32_t*>(&smBg[cur][c][kb + t4 * 4]);
                    uint32_t bg1 = *reinterpret_cast<const uint32_t*>(&smBg[cur][c][kb + 16 + t4 * 4]);
                    uint32_t sfbg = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&smSFBg[cur][c][ksf]) : 0u;
                    mma_nvfp4_m16n8k64(ag0, ag1, ag2, ag3, a0, a1, a2, a3, bg0, bg1, sfa, sfbg);

                    uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&smBu[cur][c][kb + t4 * 4]);
                    uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&smBu[cur][c][kb + 16 + t4 * 4]);
                    uint32_t sfbu = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&smSFBu[cur][c][ksf]) : 0u;
                    mma_nvfp4_m16n8k64(au0, au1, au2, au3, a0, a1, a2, a3, bu0, bu1, sfa, sfbu);
                }
                __syncthreads();
            }

            int col = i0 + warp * 8 + t4 * 2;
            if (col + 1 < I) {
                int ms0 = sh_ms[group];
                if (ms0 >= 0) {
                    float sc0 = sh_rs[group];
                    act_out[(size_t)ms0 * I + col]     = __float2bfloat16(softcap_swiglu_f32(ag0 * sc0, au0 * sc0, gate_cap, up_cap));
                    act_out[(size_t)ms0 * I + col + 1] = __float2bfloat16(softcap_swiglu_f32(ag1 * sc0, au1 * sc0, gate_cap, up_cap));
                }
                int ms1 = sh_ms[group + 8];
                if (ms1 >= 0) {
                    float sc1 = sh_rs[group + 8];
                    act_out[(size_t)ms1 * I + col]     = __float2bfloat16(softcap_swiglu_f32(ag2 * sc1, au2 * sc1, gate_cap, up_cap));
                    act_out[(size_t)ms1 * I + col + 1] = __float2bfloat16(softcap_swiglu_f32(ag3 * sc1, au3 * sc1, gate_cap, up_cap));
                }
            }
            __syncthreads();
        }
    }

    __global__ void nvfp4_moe_fc2_decode_sm121_kernel(
        const uint8_t* __restrict__ act_q,
        const uint8_t* __restrict__ act_sf,
        const float* __restrict__ act_rs,
        const int32_t* __restrict__ ex_cnt,
        const int32_t* __restrict__ ex_ms,
        const uint8_t* __restrict__ w2,
        const uint8_t* __restrict__ w2_sf,
        const float* __restrict__ w2_outer,
        int w2_outer_stride,
        float* __restrict__ down_out,
        int H, int I, int CAP
    ) {
        int ex = blockIdx.y;
        int cnt = ex_cnt[ex];
        if (cnt == 0) return;
        int h0 = blockIdx.x * 128;
        if (h0 >= H) return;

        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;

        // 3 stages x (16*80 + 128*80 + scales) = 37.6 KB < 48 KB -> 2 blocks/SM, 0 bank conflicts!
        __shared__ __align__(128) uint8_t smA[3][16][80];
        __shared__ __align__(128) uint8_t smB[3][128][80];
        __shared__ __align__(128) uint8_t smSFA[3][16][8];
        __shared__ __align__(128) uint8_t smSFB[3][128][8];
        __shared__ int32_t sh_ms[16];
        __shared__ float sh_rs[16];

        int k_bytes = I >> 1;
        int k_sf = I >> 4;
        int n_steps = I >> 7;
        size_t w_ex_off = (size_t)ex * H * k_bytes;
        size_t sf_ex_off = (size_t)ex * H * k_sf;
        float outer = w2_outer[ex * w2_outer_stride];

        for (int base = 0; base < cnt; base += 16) {
            int n_c = cnt - base;
            if (n_c > 16) n_c = 16;
            if (tid < 16) {
                if (tid < n_c) {
                    int ms = ex_ms[(size_t)ex * CAP + base + tid];
                    sh_ms[tid] = ms;
                    sh_rs[tid] = act_rs[ms] * outer;
                } else {
                    sh_ms[tid] = -1; sh_rs[tid] = 0.0f;
                }
            }
            __syncthreads();

            auto issue_load = [&](int st, int k0) {
                int kb = k0 >> 1;
                int ksf = k0 >> 4;
                if (tid < 64) {
                    int r = tid >> 2;
                    int c = (tid & 3) << 4;
                    int ms = sh_ms[r];
                    cp_async_16_z(&smA[st][r][c], act_q + (size_t)(ms >= 0 ? ms : 0) * k_bytes + kb + c, ms >= 0);
                }
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    int idx = tid + it * 256;
                    int r = idx >> 2;
                    int c = (idx & 3) << 4;
                    int h = h0 + r;
                    cp_async_16_z(&smB[st][r][c], w2 + w_ex_off + (size_t)(h < H ? h : 0) * k_bytes + kb + c, h < H);
                }
                if (tid < 16) {
                    int ms = sh_ms[tid];
                    cp_async_8_z(&smSFA[st][tid][0], act_sf + (size_t)(ms >= 0 ? ms : 0) * k_sf + ksf, ms >= 0);
                } else if (tid < 144) {
                    int r = tid - 16;
                    int h = h0 + r;
                    cp_async_8_z(&smSFB[st][r][0], w2_sf + sf_ex_off + (size_t)(h < H ? h : 0) * k_sf + ksf, h < H);
                }
                cp_async_commit();
            };

            if (n_steps > 0) issue_load(0, 0);
            if (n_steps > 1) issue_load(1, 128);

            float d[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};

            for (int step = 0; step < n_steps; ++step) {
                int cur = step % 3;
                if (step + 2 < n_steps) {
                    issue_load((step + 2) % 3, (step + 2) << 7);
                    cp_async_wait<2>();
                } else if (step + 1 < n_steps) {
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();

                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int kb = ks * 32;
                    int ksf = ks * 4;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][group][kb + t4 * 4]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][group + 8][kb + t4 * 4]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][group][kb + 16 + t4 * 4]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][group + 8][kb + 16 + t4 * 4]);
                    uint32_t sfa = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][group][ksf])
                                 : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][group + 8][ksf]) : 0u);
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int c = warp * 16 + ni * 8 + group;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[cur][c][kb + t4 * 4]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[cur][c][kb + 16 + t4 * 4]);
                        uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&smSFB[cur][c][ksf]) : 0u;
                        mma_nvfp4_m16n8k64(d[ni][0], d[ni][1], d[ni][2], d[ni][3], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
                __syncthreads();
            }

            int ms0 = sh_ms[group];
            int ms1 = sh_ms[group + 8];
            float sc0 = sh_rs[group];
            float sc1 = sh_rs[group + 8];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int col = h0 + warp * 16 + ni * 8 + t4 * 2;
                if (col + 1 < H) {
                    if (ms0 >= 0) {
                        down_out[(size_t)ms0 * H + col]     = d[ni][0] * sc0;
                        down_out[(size_t)ms0 * H + col + 1] = d[ni][1] * sc0;
                    }
                    if (ms1 >= 0) {
                        down_out[(size_t)ms1 * H + col]     = d[ni][2] * sc1;
                        down_out[(size_t)ms1 * H + col + 1] = d[ni][3] * sc1;
                    }
                }
            }
            __syncthreads();
        }
    }

    // =========================================================================
    // 4. SM121a MXFP8 MoE Decode & Prefill (BM=64, BK=128, 0-bank-conflict XOR swizzle!)
    // =========================================================================

    template <bool INTERLEAVED>
    __global__ void mxfp8_moe_fc1_decode_sm121_kernel(
        const uint8_t* __restrict__ x_q,
        const uint8_t* __restrict__ x_sf,
        const int32_t* __restrict__ ex_cnt,
        const int32_t* __restrict__ ex_tok,
        const int32_t* __restrict__ ex_ms,
        const uint8_t* __restrict__ w13,
        const uint8_t* __restrict__ w13_sf,
        int s_rows_per_ex, int s_row_div,
        __nv_bfloat16* __restrict__ act_out,
        int I, int K, int CAP, float gate_cap, float up_cap
    ) {
        int ex = blockIdx.y;
        int cnt = ex_cnt[ex];
        if (cnt == 0) return;
        int i0 = blockIdx.x * 64;
        if (i0 >= I) return;

        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;

        __shared__ __align__(128) uint8_t smA[2][16][128];
        __shared__ __align__(128) uint8_t smBg[2][64][128];
        __shared__ __align__(128) uint8_t smBu[2][64][128];
        __shared__ __align__(128) uint8_t smSFA[2][16][4];
        __shared__ __align__(128) uint8_t smSFBg[2][64][4];
        __shared__ __align__(128) uint8_t smSFBu[2][64][4];
        __shared__ int32_t sh_tok[16];
        __shared__ int32_t sh_ms[16];

        int k_sf = K >> 5;
        int n_steps = K >> 7;
        size_t w_ex_off = (size_t)ex * (2 * I) * K;
        size_t sf_ex_off = (size_t)ex * s_rows_per_ex * k_sf;

        for (int base = 0; base < cnt; base += 16) {
            int n_c = cnt - base;
            if (n_c > 16) n_c = 16;
            if (tid < 16) {
                if (tid < n_c) {
                    sh_tok[tid] = ex_tok[(size_t)ex * CAP + base + tid];
                    sh_ms[tid] = ex_ms[(size_t)ex * CAP + base + tid];
                } else {
                    sh_tok[tid] = -1; sh_ms[tid] = -1;
                }
            }
            __syncthreads();

            auto issue_load = [&](int st, int k0) {
                int ksf = k0 >> 5;
                if (tid < 128) {
                    int r = tid >> 3;
                    int c = (tid & 7) << 4;
                    int tok = sh_tok[r];
                    cp_async_16_z(&smA[st][r][swiz128(r, c)], x_q + (size_t)(tok >= 0 ? tok : 0) * K + k0 + c, tok >= 0);
                }
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    int idx = tid + it * 256;
                    int r = idx >> 3;
                    int c = (idx & 7) << 4;
                    int cs = swiz128(r, c);
                    int col = i0 + r;
                    bool ok = (col < I);
                    int row_g = INTERLEAVED ? (2 * col) : col;
                    int row_u = INTERLEAVED ? (2 * col + 1) : (I + col);
                    cp_async_16_z(&smBg[st][r][cs], w13 + w_ex_off + (size_t)(ok ? row_g : 0) * K + k0 + c, ok);
                    cp_async_16_z(&smBu[st][r][cs], w13 + w_ex_off + (size_t)(ok ? row_u : 0) * K + k0 + c, ok);
                }
                if (tid < 16) {
                    int tok = sh_tok[tid];
                    cp_async_4_z(&smSFA[st][tid][0], x_sf + (size_t)(tok >= 0 ? tok : 0) * k_sf + ksf, tok >= 0);
                } else if (tid < 80) {
                    int r = tid - 16;
                    int col = i0 + r;
                    bool ok = (col < I);
                    int row_g = INTERLEAVED ? (2 * col) : col;
                    cp_async_4_z(&smSFBg[st][r][0], w13_sf + sf_ex_off + (size_t)(ok ? (row_g / s_row_div) : 0) * k_sf + ksf, ok);
                } else if (tid < 144) {
                    int r = tid - 80;
                    int col = i0 + r;
                    bool ok = (col < I);
                    int row_u = INTERLEAVED ? (2 * col + 1) : (I + col);
                    cp_async_4_z(&smSFBu[st][r][0], w13_sf + sf_ex_off + (size_t)(ok ? (row_u / s_row_div) : 0) * k_sf + ksf, ok);
                }
                cp_async_commit();
            };

            if (n_steps > 0) issue_load(0, 0);

            float ag0=0.f, ag1=0.f, ag2=0.f, ag3=0.f;
            float au0=0.f, au1=0.f, au2=0.f, au3=0.f;

            for (int step = 0; step < n_steps; ++step) {
                int cur = step & 1;
                int nxt = cur ^ 1;
                if (step + 1 < n_steps) {
                    issue_load(nxt, (step + 1) << 7);
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int kb0 = ks * 32;
                    int kb1 = kb0 + 16;
                    int off0_g = swiz128(group, kb0) + t4 * 4;
                    int off1_g = swiz128(group, kb1) + t4 * 4;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][group][off0_g]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][group + 8][off0_g]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][group][off1_g]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][group + 8][off1_g]);
                    uint32_t sfa = (t4 == 0) ? (uint32_t)smSFA[cur][group][ks]
                                 : ((t4 == 1) ? (uint32_t)smSFA[cur][group + 8][ks] : 0u);
                    int c = warp * 8 + group;
                    uint32_t bg0 = *reinterpret_cast<const uint32_t*>(&smBg[cur][c][off0_g]);
                    uint32_t bg1 = *reinterpret_cast<const uint32_t*>(&smBg[cur][c][off1_g]);
                    uint32_t sfbg = (t4 == 0) ? (uint32_t)smSFBg[cur][c][ks] : 0u;
                    mma_mxfp8_m16n8k32(ag0, ag1, ag2, ag3, a0, a1, a2, a3, bg0, bg1, sfa, sfbg);

                    uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&smBu[cur][c][off0_g]);
                    uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&smBu[cur][c][off1_g]);
                    uint32_t sfbu = (t4 == 0) ? (uint32_t)smSFBu[cur][c][ks] : 0u;
                    mma_mxfp8_m16n8k32(au0, au1, au2, au3, a0, a1, a2, a3, bu0, bu1, sfa, sfbu);
                }
                __syncthreads();
            }

            int col = i0 + warp * 8 + t4 * 2;
            if (col + 1 < I) {
                int ms0 = sh_ms[group];
                if (ms0 >= 0) {
                    act_out[(size_t)ms0 * I + col]     = __float2bfloat16(softcap_swiglu_f32(ag0, au0, gate_cap, up_cap));
                    act_out[(size_t)ms0 * I + col + 1] = __float2bfloat16(softcap_swiglu_f32(ag1, au1, gate_cap, up_cap));
                }
                int ms1 = sh_ms[group + 8];
                if (ms1 >= 0) {
                    act_out[(size_t)ms1 * I + col]     = __float2bfloat16(softcap_swiglu_f32(ag2, au2, gate_cap, up_cap));
                    act_out[(size_t)ms1 * I + col + 1] = __float2bfloat16(softcap_swiglu_f32(ag3, au3, gate_cap, up_cap));
                }
            }
            __syncthreads();
        }
    }

    __global__ void mxfp8_moe_fc2_decode_sm121_kernel(
        const uint8_t* __restrict__ act_q,
        const uint8_t* __restrict__ act_sf,
        const int32_t* __restrict__ ex_cnt,
        const int32_t* __restrict__ ex_ms,
        const uint8_t* __restrict__ w2,
        const uint8_t* __restrict__ w2_sf,
        int s_rows_per_ex, int s_row_div,
        float* __restrict__ down_out,
        int H, int I, int CAP
    ) {
        int ex = blockIdx.y;
        int cnt = ex_cnt[ex];
        if (cnt == 0) return;
        int h0 = blockIdx.x * 128;
        if (h0 >= H) return;

        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;

        __shared__ __align__(128) uint8_t smA[2][16][128];
        __shared__ __align__(128) uint8_t smB[2][128][128];
        __shared__ __align__(128) uint8_t smSFA[2][16][4];
        __shared__ __align__(128) uint8_t smSFB[2][128][4];
        __shared__ int32_t sh_ms[16];

        int k_sf = I >> 5;
        int n_steps = I >> 7;
        size_t w_ex_off = (size_t)ex * H * I;
        size_t sf_ex_off = (size_t)ex * s_rows_per_ex * k_sf;

        for (int base = 0; base < cnt; base += 16) {
            int n_c = cnt - base;
            if (n_c > 16) n_c = 16;
            if (tid < 16) sh_ms[tid] = (tid < n_c) ? ex_ms[(size_t)ex * CAP + base + tid] : -1;
            __syncthreads();

            auto issue_load = [&](int st, int k0) {
                int ksf = k0 >> 5;
                if (tid < 128) {
                    int r = tid >> 3;
                    int c = (tid & 7) << 4;
                    int ms = sh_ms[r];
                    cp_async_16_z(&smA[st][r][swiz128(r, c)], act_q + (size_t)(ms >= 0 ? ms : 0) * I + k0 + c, ms >= 0);
                }
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int idx = tid + it * 256;
                    int r = idx >> 3;
                    int c = (idx & 7) << 4;
                    int h = h0 + r;
                    cp_async_16_z(&smB[st][r][swiz128(r, c)], w2 + w_ex_off + (size_t)(h < H ? h : 0) * I + k0 + c, h < H);
                }
                if (tid < 16) {
                    int ms = sh_ms[tid];
                    cp_async_4_z(&smSFA[st][tid][0], act_sf + (size_t)(ms >= 0 ? ms : 0) * k_sf + ksf, ms >= 0);
                } else if (tid < 144) {
                    int r = tid - 16;
                    int h = h0 + r;
                    cp_async_4_z(&smSFB[st][r][0], w2_sf + sf_ex_off + (size_t)(h < H ? (h / s_row_div) : 0) * k_sf + ksf, h < H);
                }
                cp_async_commit();
            };

            if (n_steps > 0) issue_load(0, 0);

            float d[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};

            for (int step = 0; step < n_steps; ++step) {
                int cur = step & 1;
                int nxt = cur ^ 1;
                if (step + 1 < n_steps) {
                    issue_load(nxt, (step + 1) << 7);
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int kb0 = ks * 32;
                    int kb1 = kb0 + 16;
                    int off0_g = swiz128(group, kb0) + t4 * 4;
                    int off1_g = swiz128(group, kb1) + t4 * 4;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][group][off0_g]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][group + 8][off0_g]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][group][off1_g]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][group + 8][off1_g]);
                    uint32_t sfa = (t4 == 0) ? (uint32_t)smSFA[cur][group][ks]
                                 : ((t4 == 1) ? (uint32_t)smSFA[cur][group + 8][ks] : 0u);
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int c = warp * 16 + ni * 8 + group;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[cur][c][off0_g]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[cur][c][off1_g]);
                        uint32_t sfb = (t4 == 0) ? (uint32_t)smSFB[cur][c][ks] : 0u;
                        mma_mxfp8_m16n8k32(d[ni][0], d[ni][1], d[ni][2], d[ni][3], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
                __syncthreads();
            }

            int ms0 = sh_ms[group];
            int ms1 = sh_ms[group + 8];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int col = h0 + warp * 16 + ni * 8 + t4 * 2;
                if (col + 1 < H) {
                    if (ms0 >= 0) {
                        down_out[(size_t)ms0 * H + col]     = d[ni][0];
                        down_out[(size_t)ms0 * H + col + 1] = d[ni][1];
                    }
                    if (ms1 >= 0) {
                        down_out[(size_t)ms1 * H + col]     = d[ni][2];
                        down_out[(size_t)ms1 * H + col + 1] = d[ni][3];
                    }
                }
            }
            __syncthreads();
        }
    }

    // MXFP8 FC1 prefill v23: BM=64, BN_I=64 (64g+64u), BK=64, 8 warps, 3-stage cp.async, XOR-swizzled [64][64],
    // 100% async cp_async_4_z scale loads (4-slot ring on even steps) + hardware ldmatrix.x4!
    // 40,192 B dynamic SMEM -> guaranteed 2 CTAs/SM, 0 bank conflicts, FUSED SMEM SwiGLU -> MXFP8 quantize!
    template <bool INTERLEAVED>
    __global__ void mxfp8_moe_fc1_prefill_sm121_kernel(
        const uint8_t* __restrict__ x_q0,
        const uint8_t* __restrict__ x_sf0,
        const int32_t* __restrict__ tok_s,
        const uint8_t* __restrict__ w13,
        const uint8_t* __restrict__ w13_sf,
        int s_rows_per_ex, int s_row_div,
        const int32_t* __restrict__ tile_ex,
        const int32_t* __restrict__ tile_m0,
        const int32_t* __restrict__ tile_m1,
        uint8_t* __restrict__ act_q,
        uint8_t* __restrict__ act_sf,
        int I, int K, float gate_cap, float up_cap
    ) {
        int ex = tile_ex[blockIdx.y];
        if (ex < 0) return;
        int m0 = tile_m0[blockIdx.y];
        int m1 = tile_m1[blockIdx.y];
        int i0 = blockIdx.x * 64;

        extern __shared__ uint8_t dyn_smem[];
        uint8_t (*smA)[64][64]   = reinterpret_cast<uint8_t (*)[64][64]>(dyn_smem);           // 12,288 B
        uint8_t (*smBg)[64][64]  = reinterpret_cast<uint8_t (*)[64][64]>(dyn_smem + 12288);   // 12,288 B
        uint8_t (*smBu)[64][64]  = reinterpret_cast<uint8_t (*)[64][64]>(dyn_smem + 24576);   // 12,288 B
        uint8_t (*smSFA)[64][4]  = reinterpret_cast<uint8_t (*)[64][4]>(dyn_smem + 36864);    //  1,024 B (4 slots)
        uint8_t (*smSFBg)[64][4] = reinterpret_cast<uint8_t (*)[64][4]>(dyn_smem + 37888);    //  1,024 B (4 slots)
        uint8_t (*smSFBu)[64][4] = reinterpret_cast<uint8_t (*)[64][4]>(dyn_smem + 38912);    //  1,024 B (4 slots)
        int32_t* sh_tok          = reinterpret_cast<int32_t*>(dyn_smem + 39936);              //    256 B (tot 40,192 B)

        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int wm = warp >> 2;
        int wn = warp & 3;
        int group = lane >> 2;
        int t4 = lane & 3;

        if (tid < 64) sh_tok[tid] = ((m0 + tid) < m1) ? tok_s[m0 + tid] : -1;
        __syncthreads();

        int k_sf = K >> 5;
        int n_steps = K >> 6;  // BK = 64
        bool sf_aligned4 = ((k_sf & 3) == 0);
        size_t w_ex_off = (size_t)ex * (2 * I) * K;
        size_t sf_ex_off = (size_t)ex * s_rows_per_ex * k_sf;

        auto issue_load = [&](int st, int step_idx) {
            int k0 = step_idx << 6;
            int r = tid >> 2;
            int c = (tid & 3) << 4;
            int cs = c ^ ((r & 3) << 4);
            int tok = sh_tok[r];
            cp_async_16_z(&smA[st][r][cs], x_q0 + (size_t)(tok >= 0 ? tok : 0) * K + k0 + c, tok >= 0);
            int col = i0 + r;
            bool ok = (col < I);
            int row_g = INTERLEAVED ? (2 * col) : col;
            int row_u = INTERLEAVED ? (2 * col + 1) : (I + col);
            cp_async_16_z(&smBg[st][r][cs], w13 + w_ex_off + (size_t)(ok ? row_g : 0) * K + k0 + c, ok);
            cp_async_16_z(&smBu[st][r][cs], w13 + w_ex_off + (size_t)(ok ? row_u : 0) * K + k0 + c, ok);

            if (sf_aligned4) {
                if ((step_idx & 1) == 0) {
                    int sfs = (step_idx >> 1) & 3;
                    int ksf = step_idx << 1;
                    if (tid < 64) {
                        int tk = sh_tok[tid];
                        cp_async_4_z(&smSFA[sfs][tid][0], x_sf0 + (size_t)(tk >= 0 ? tk : 0) * k_sf + ksf, tk >= 0);
                    } else if (tid < 128) {
                        int nr = tid - 64;
                        int nc = i0 + nr;
                        bool okn = (nc < I);
                        int rg = INTERLEAVED ? (2 * nc) : nc;
                        cp_async_4_z(&smSFBg[sfs][nr][0], w13_sf + sf_ex_off + (size_t)(okn ? (rg / s_row_div) : 0) * k_sf + ksf, okn);
                    } else if (tid < 192) {
                        int nr = tid - 128;
                        int nc = i0 + nr;
                        bool okn = (nc < I);
                        int ru = INTERLEAVED ? (2 * nc + 1) : (I + nc);
                        cp_async_4_z(&smSFBu[sfs][nr][0], w13_sf + sf_ex_off + (size_t)(okn ? (ru / s_row_div) : 0) * k_sf + ksf, okn);
                    }
                }
                cp_async_commit();
            } else {
                cp_async_commit();
                int ksf = step_idx << 1;
                int sfs = step_idx & 3;
                if (tid < 64) {
                    int tk = sh_tok[tid];
                    if (tk >= 0) {
                        const uint8_t* p = x_sf0 + (size_t)tk * k_sf + ksf;
                        smSFA[sfs][tid][0] = p[0]; smSFA[sfs][tid][1] = p[1];
                    } else { smSFA[sfs][tid][0] = 0; smSFA[sfs][tid][1] = 0; }
                } else if (tid < 128) {
                    int nr = tid - 64; int nc = i0 + nr;
                    if (nc < I) {
                        int rg = INTERLEAVED ? (2 * nc) : nc;
                        const uint8_t* p = w13_sf + sf_ex_off + (size_t)(rg / s_row_div) * k_sf + ksf;
                        smSFBg[sfs][nr][0] = p[0]; smSFBg[sfs][nr][1] = p[1];
                    } else { smSFBg[sfs][nr][0] = 0; smSFBg[sfs][nr][1] = 0; }
                } else if (tid < 192) {
                    int nr = tid - 128; int nc = i0 + nr;
                    if (nc < I) {
                        int ru = INTERLEAVED ? (2 * nc + 1) : (I + nc);
                        const uint8_t* p = w13_sf + sf_ex_off + (size_t)(ru / s_row_div) * k_sf + ksf;
                        smSFBu[sfs][nr][0] = p[0]; smSFBu[sfs][nr][1] = p[1];
                    } else { smSFBu[sfs][nr][0] = 0; smSFBu[sfs][nr][1] = 0; }
                }
            }
        };

        if (n_steps > 0) issue_load(0, 0);
        if (n_steps > 1) issue_load(1, 1);

        float ag[2][2][4];
        float au[2][2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            for (int ni = 0; ni < 2; ++ni)
                for (int t = 0; t < 4; ++t) { ag[mi][ni][t] = 0.f; au[mi][ni][t] = 0.f; }

        for (int step = 0; step < n_steps; ++step) {
            int cur = step % 3;
            int sfs = sf_aligned4 ? ((step >> 1) & 3) : (step & 3);
            int sf_off = sf_aligned4 ? ((step & 1) << 1) : 0;
            if (step + 2 < n_steps) {
                issue_load((step + 2) % 3, step + 2);
                cp_async_wait<2>();
            } else if (step + 1 < n_steps) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int sfi = sf_off + ks;
                uint32_t a_reg[2][4];
                uint32_t sfa_reg[2];
                int a_row_sub = lane & 15;
                int a_c_sw = (ks * 32 + ((lane >> 4) << 4)) ^ ((a_row_sub & 3) << 4);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int r_base = wm * 32 + mi * 16;
                    uint32_t aaddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smA[cur][r_base + a_row_sub][a_c_sw]));
                    ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], aaddr);
                    int r0 = r_base + group;
                    sfa_reg[mi] = (t4 == 0) ? (uint32_t)smSFA[sfs][r0][sfi]
                                : ((t4 == 1) ? (uint32_t)smSFA[sfs][r0 + 8][sfi] : 0u);
                }
                int b_sub = lane & 7;
                int b_k_half = (lane >> 3) & 1;
                int b_n_half = lane >> 4;
                int b_row = wn * 16 + (b_n_half << 3) + b_sub;
                int b_c_sw = (ks * 32 + (b_k_half << 4)) ^ ((b_row & 3) << 4);
                uint32_t bg0, bg1, bg2, bg3, bu0, bu1, bu2, bu3;
                ldmatrix_x4(bg0, bg1, bg2, bg3, static_cast<uint32_t>(__cvta_generic_to_shared(&smBg[cur][b_row][b_c_sw])));
                ldmatrix_x4(bu0, bu1, bu2, bu3, static_cast<uint32_t>(__cvta_generic_to_shared(&smBu[cur][b_row][b_c_sw])));
                int c0_0 = wn * 16 + group;
                int c0_1 = c0_0 + 8;
                uint32_t sfbg0 = (t4 == 0) ? (uint32_t)smSFBg[sfs][c0_0][sfi] : 0u;
                uint32_t sfbg1 = (t4 == 0) ? (uint32_t)smSFBg[sfs][c0_1][sfi] : 0u;
                uint32_t sfbu0 = (t4 == 0) ? (uint32_t)smSFBu[sfs][c0_0][sfi] : 0u;
                uint32_t sfbu1 = (t4 == 0) ? (uint32_t)smSFBu[sfs][c0_1][sfi] : 0u;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_mxfp8_m16n8k32(ag[mi][0][0], ag[mi][0][1], ag[mi][0][2], ag[mi][0][3],
                                       a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], bg0, bg1, sfa_reg[mi], sfbg0);
                    mma_mxfp8_m16n8k32(au[mi][0][0], au[mi][0][1], au[mi][0][2], au[mi][0][3],
                                       a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], bu0, bu1, sfa_reg[mi], sfbu0);
                    mma_mxfp8_m16n8k32(ag[mi][1][0], ag[mi][1][1], ag[mi][1][2], ag[mi][1][3],
                                       a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], bg2, bg3, sfa_reg[mi], sfbg1);
                    mma_mxfp8_m16n8k32(au[mi][1][0], au[mi][1][1], au[mi][1][2], au[mi][1][3],
                                       a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], bu2, bu3, sfa_reg[mi], sfbu1);
                }
            }
            __syncthreads();
        }

        // Fused SMEM SwiGLU -> MXFP8 Quantize directly into act_q & act_sf (ZERO act_bf16 DRAM!)
        float (*sm_act)[64] = reinterpret_cast<float (*)[64]>(dyn_smem);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int rl0 = wm * 32 + mi * 16 + group;
            int rl1 = rl0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int cl = wn * 16 + ni * 8 + t4 * 2;
                sm_act[rl0][cl]     = softcap_swiglu_f32(ag[mi][ni][0], au[mi][ni][0], gate_cap, up_cap);
                sm_act[rl0][cl + 1] = softcap_swiglu_f32(ag[mi][ni][1], au[mi][ni][1], gate_cap, up_cap);
                sm_act[rl1][cl]     = softcap_swiglu_f32(ag[mi][ni][2], au[mi][ni][2], gate_cap, up_cap);
                sm_act[rl1][cl + 1] = softcap_swiglu_f32(ag[mi][ni][3], au[mi][ni][3], gate_cap, up_cap);
            }
        }
        __syncthreads();

        if (tid < 128) {
            int rl = tid >> 1;
            int blk = tid & 1;
            int col0 = i0 + blk * 32;
            if (sh_tok[rl] >= 0 && col0 < I) {
                int r_dst = m0 + rl;
                const float* sp = &sm_act[rl][blk * 32];
                float gmax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) gmax = fmaxf(gmax, fabsf(sp[j]));
                uint8_t u_exp;
                float inv_sc;
                if (gmax == 0.0f) {
                    u_exp = 0;
                    inv_sc = 0.0f;
                } else {
                    float need = gmax * (1.0f / 448.0f);
                    uint32_t bits = __float_as_uint(need);
                    int exp_unbiased = ((int)((bits >> 23) & 0xFFu)) - 127;
                    if ((bits & 0x7FFFFFu) != 0u) exp_unbiased += 1;
                    int biased = exp_unbiased + 127;
                    if (biased < 1) biased = 1;
                    if (biased > 254) biased = 254;
                    u_exp = static_cast<uint8_t>(biased);
                    float sc = __uint_as_float(static_cast<uint32_t>(biased) << 23);
                    inv_sc = 1.0f / sc;
                }
                act_sf[(size_t)r_dst * (I >> 5) + (col0 >> 5)] = u_exp;
                uint16_t pk[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    pk[j] = quant_e4m3x2(sp[2 * j] * inv_sc, sp[2 * j + 1] * inv_sc);
                }
                uint4* dst = reinterpret_cast<uint4*>(act_q + (size_t)r_dst * I + col0);
                dst[0] = *reinterpret_cast<const uint4*>(&pk[0]);
                dst[1] = *reinterpret_cast<const uint4*>(&pk[8]);
            }
        }
    }

    // MXFP8 FC2 prefill v23: BM=64, BN=128, BK=64, 8 warps, 3-stage cp.async, XOR-swizzled [64][64]/[128][64],
    // 100% async cp_async_4_z scale loads + hardware ldmatrix.x4! 39,936 B SMEM -> 2 CTAs/SM!
    __global__ void mxfp8_moe_fc2_prefill_sm121_kernel(
        const uint8_t* __restrict__ act_q,
        const uint8_t* __restrict__ act_sf,
        const uint8_t* __restrict__ w2,
        const uint8_t* __restrict__ w2_sf,
        int s_rows_per_ex, int s_row_div,
        const int32_t* __restrict__ tile_ex,
        const int32_t* __restrict__ tile_m0,
        const int32_t* __restrict__ tile_m1,
        __nv_bfloat16* __restrict__ down_bf16,
        int H, int I
    ) {
        int ex = tile_ex[blockIdx.y];
        if (ex < 0) return;
        int m0 = tile_m0[blockIdx.y];
        int m1 = tile_m1[blockIdx.y];
        int h0 = blockIdx.x * 128;

        extern __shared__ uint8_t dyn_smem[];
        uint8_t (*smA)[64][64]  = reinterpret_cast<uint8_t (*)[64][64]>(dyn_smem);           // 12,288 B
        uint8_t (*smB)[128][64] = reinterpret_cast<uint8_t (*)[128][64]>(dyn_smem + 12288);  // 24,576 B
        uint8_t (*smSFA)[64][4] = reinterpret_cast<uint8_t (*)[64][4]>(dyn_smem + 36864);    //  1,024 B (4 slots)
        uint8_t (*smSFB)[128][4]= reinterpret_cast<uint8_t (*)[128][4]>(dyn_smem + 37888);   //  2,048 B (4 slots -> tot 39,936 B)

        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int wm = warp >> 2;
        int wn = warp & 3;
        int group = lane >> 2;
        int t4 = lane & 3;

        int k_sf = I >> 5;
        int n_steps = I >> 6;  // BK = 64
        bool sf_aligned4 = ((k_sf & 3) == 0);
        size_t w_ex_off = (size_t)ex * H * I;
        size_t sf_ex_off = (size_t)ex * s_rows_per_ex * k_sf;

        auto issue_load = [&](int st, int step_idx) {
            int k0 = step_idx << 6;
            {
                int r = tid >> 2;
                int c = (tid & 3) << 4;
                int cs = c ^ ((r & 3) << 4);
                bool om = (m0 + r) < m1;
                cp_async_16_z(&smA[st][r][cs], act_q + (size_t)(om ? (m0 + r) : m0) * I + k0 + c, om);
            }
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx = tid + it * 256;
                int r = idx >> 2;
                int c = (idx & 3) << 4;
                int cs = c ^ ((r & 3) << 4);
                int h = h0 + r;
                cp_async_16_z(&smB[st][r][cs], w2 + w_ex_off + (size_t)(h < H ? h : 0) * I + k0 + c, h < H);
            }

            if (sf_aligned4) {
                if ((step_idx & 1) == 0) {
                    int sfs = (step_idx >> 1) & 3;
                    int ksf = step_idx << 1;
                    if (tid < 64) {
                        bool om = (m0 + tid) < m1;
                        cp_async_4_z(&smSFA[sfs][tid][0], act_sf + (size_t)(om ? (m0 + tid) : m0) * k_sf + ksf, om);
                    } else if (tid < 192) {
                        int r = tid - 64;
                        int h = h0 + r;
                        bool okh = (h < H);
                        cp_async_4_z(&smSFB[sfs][r][0], w2_sf + sf_ex_off + (size_t)(okh ? (h / s_row_div) : 0) * k_sf + ksf, okh);
                    }
                }
                cp_async_commit();
            } else {
                cp_async_commit();
                int ksf = step_idx << 1;
                int sfs = step_idx & 3;
                if (tid < 64) {
                    bool om = (m0 + tid) < m1;
                    if (om) {
                        const uint8_t* p = act_sf + (size_t)(m0 + tid) * k_sf + ksf;
                        smSFA[sfs][tid][0] = p[0]; smSFA[sfs][tid][1] = p[1];
                    } else { smSFA[sfs][tid][0] = 0; smSFA[sfs][tid][1] = 0; }
                } else if (tid < 192) {
                    int r = tid - 64; int h = h0 + r;
                    if (h < H) {
                        const uint8_t* p = w2_sf + sf_ex_off + (size_t)(h / s_row_div) * k_sf + ksf;
                        smSFB[sfs][r][0] = p[0]; smSFB[sfs][r][1] = p[1];
                    } else { smSFB[sfs][r][0] = 0; smSFB[sfs][r][1] = 0; }
                }
            }
        };

        if (n_steps > 0) issue_load(0, 0);
        if (n_steps > 1) issue_load(1, 1);

        float acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            for (int ni = 0; ni < 4; ++ni)
                for (int t = 0; t < 4; ++t) acc[mi][ni][t] = 0.f;

        for (int step = 0; step < n_steps; ++step) {
            int cur = step % 3;
            int sfs = sf_aligned4 ? ((step >> 1) & 3) : (step & 3);
            int sf_off = sf_aligned4 ? ((step & 1) << 1) : 0;
            if (step + 2 < n_steps) {
                issue_load((step + 2) % 3, step + 2);
                cp_async_wait<2>();
            } else if (step + 1 < n_steps) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int sfi = sf_off + ks;
                uint32_t a_reg[2][4];
                uint32_t sfa_reg[2];
                int a_row_sub = lane & 15;
                int a_c_sw = (ks * 32 + ((lane >> 4) << 4)) ^ ((a_row_sub & 3) << 4);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int r_base = wm * 32 + mi * 16;
                    uint32_t aaddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smA[cur][r_base + a_row_sub][a_c_sw]));
                    ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], aaddr);
                    int r0 = r_base + group;
                    sfa_reg[mi] = (t4 == 0) ? (uint32_t)smSFA[sfs][r0][sfi]
                                : ((t4 == 1) ? (uint32_t)smSFA[sfs][r0 + 8][sfi] : 0u);
                }
                int b_sub = lane & 7;
                int b_k_half = (lane >> 3) & 1;
                int b_n_half = lane >> 4;
                #pragma unroll
                for (int np = 0; np < 2; ++np) {
                    int b_row = wn * 32 + np * 16 + (b_n_half << 3) + b_sub;
                    int b_c_sw = (ks * 32 + (b_k_half << 4)) ^ ((b_row & 3) << 4);
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, static_cast<uint32_t>(__cvta_generic_to_shared(&smB[cur][b_row][b_c_sw])));
                    int n0 = np * 2;
                    int n1 = n0 + 1;
                    int c0_0 = wn * 32 + n0 * 8 + group;
                    int c0_1 = c0_0 + 8;
                    uint32_t sfb0 = (t4 == 0) ? (uint32_t)smSFB[sfs][c0_0][sfi] : 0u;
                    uint32_t sfb1 = (t4 == 0) ? (uint32_t)smSFB[sfs][c0_1][sfi] : 0u;
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        mma_mxfp8_m16n8k32(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                                           a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1, sfa_reg[mi], sfb0);
                        mma_mxfp8_m16n8k32(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                                           a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b2, b3, sfa_reg[mi], sfb1);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = m0 + wm * 32 + mi * 16 + group;
            int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c = h0 + wn * 32 + ni * 8 + t4 * 2;
                if (c + 1 < H) {
                    if (r0 < m1) {
                        *reinterpret_cast<__nv_bfloat162*>(down_bf16 + (size_t)r0 * H + c) =
                            __float22bfloat162_rn(make_float2(acc[mi][ni][0], acc[mi][ni][1]));
                    }
                    if (r1 < m1) {
                        *reinterpret_cast<__nv_bfloat162*>(down_bf16 + (size_t)r1 * H + c) =
                            __float22bfloat162_rn(make_float2(acc[mi][ni][2], acc[mi][ni][3]));
                    }
                }
            }
        }
    }

    // =========================================================================
    // 5. Row-Invariant BF16 Tensor Core Linear (3-stage cp.async, 0-bank-conflict!)
    // =========================================================================
    template <int M_TILES, int NS>
    __global__ void bf16_linear_mma_rows_sm121_kernel(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int M, int N, int K, float softcap
    ) {
        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;
        int n0 = blockIdx.x * 64;

        __shared__ __align__(128) __nv_bfloat16 smW[NS][64][64];
        __shared__ __align__(128) __nv_bfloat16 smX[NS][M_TILES * 16][64];

        int n_steps = K >> 6;

        auto issue_load = [&](int st, int k0) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int idx = tid + it * 128;
                int r = idx >> 3;
                int c = (idx & 7) << 3;
                int cs = c ^ ((r & 7) << 3);
                cp_async_16_z(&smW[st][r][cs], W + (size_t)(n0 + r) * K + k0 + c, (n0 + r) < N);
            }
            constexpr int X_TOT = M_TILES * 16 * 8;
            for (int idx = tid; idx < X_TOT; idx += 128) {
                int r = idx >> 3;
                int c = (idx & 7) << 3;
                int cs = c ^ ((r & 7) << 3);
                cp_async_16_z(&smX[st][r][cs], X + (size_t)r * K + k0 + c, r < M);
            }
            cp_async_commit();
        };

        if (n_steps > 0) issue_load(0, 0);
        if constexpr (NS >= 3) {
            if (n_steps > 1) issue_load(1, 64);
        }

        float acc[M_TILES][2][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            for (int ni = 0; ni < 2; ++ni)
                for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

        for (int step = 0; step < n_steps; ++step) {
            int cur = step % NS;
            if constexpr (NS >= 3) {
                if (step + 2 < n_steps) {
                    issue_load((step + 2) % NS, (step + 2) << 6);
                    cp_async_wait<2>();
                } else if (step + 1 < n_steps) {
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
            } else {
                if (step + 1 < n_steps) {
                    issue_load((step + 1) & 1, (step + 1) << 6);
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int kk0 = ks * 16;
                int kk1 = kk0 + 8;
                int c0 = warp * 16 + group;
                int c1 = c0 + 8;
                int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
                int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
                uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&smW[cur][c0][o0]);
                uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&smW[cur][c0][o1]);
                uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&smW[cur][c1][o0]);
                uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&smW[cur][c1][o1]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int r0 = mt * 16 + group;
                    int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smX[cur][r0][o0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smX[cur][r1][o0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smX[cur][r0][o1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smX[cur][r1][o1]);
                    mma_bf16_m16n8k16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0);
                    mma_bf16_m16n8k16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b0_1, b1_1);
                }
            }
            __syncthreads();
        }

        int n_base = n0 + warp * 16;
        float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        auto apply_cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (tanhf(v * inv_cap) * softcap) : v;
        };
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int c = n_base + ni * 8 + t4 * 2;
                if (r0 < M) {
                    if (c < N) { float v = apply_cap(acc[mt][ni][0]); if (out_f32) out_f32[(size_t)r0 * N + c] = v; else out_bf16[(size_t)r0 * N + c] = __float2bfloat16(v); }
                    if (c + 1 < N) { float v = apply_cap(acc[mt][ni][1]); if (out_f32) out_f32[(size_t)r0 * N + c + 1] = v; else out_bf16[(size_t)r0 * N + c + 1] = __float2bfloat16(v); }
                }
                if (r1 < M) {
                    if (c < N) { float v = apply_cap(acc[mt][ni][2]); if (out_f32) out_f32[(size_t)r1 * N + c] = v; else out_bf16[(size_t)r1 * N + c] = __float2bfloat16(v); }
                    if (c + 1 < N) { float v = apply_cap(acc[mt][ni][3]); if (out_f32) out_f32[(size_t)r1 * N + c + 1] = v; else out_bf16[(size_t)r1 * N + c + 1] = __float2bfloat16(v); }
                }
            }
        }
    }

    // Zero-smW direct-register BF16 Tensor Core Linear (`BK=64`, double-buffered swizzled `smX`, `BN = N_WARPS * WARP_NT * 8`)
    template <int M_TILES, int WARP_NT, int N_WARPS = 4>
    __global__ void bf16_linear_reg_v3_kernel(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int M, int N, int K, float softcap
    ) {
        constexpr int BN = N_WARPS * WARP_NT * 8;
        constexpr int N_TH = N_WARPS * 32;
        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;
        int n0 = blockIdx.x * BN;
        int row0 = n0 + warp * (WARP_NT * 8);

        __shared__ __align__(128) __nv_bfloat16 smX[2][M_TILES * 16][64];
        int n_steps = K >> 6;

        auto load_x = [&](int st, int k0) {
            constexpr int X_TOT = M_TILES * 16 * 8;
            for (int idx = tid; idx < X_TOT; idx += N_TH) {
                int r = idx >> 3;
                int c = (idx & 7) << 3;
                int cs = c ^ ((r & 7) << 3);
                cp_async_16_z(&smX[st][r][cs], X + (size_t)r * K + k0 + c, r < M);
            }
            cp_async_commit();
        };

        if (n_steps > 0) load_x(0, 0);

        float acc[M_TILES][WARP_NT][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            for (int ni = 0; ni < WARP_NT; ++ni)
                for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

        bool ok0 = (row0 + group) < N;
        bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
        const __nv_bfloat16* w_r0 = W + (size_t)(ok0 ? (row0 + group) : 0) * K;
        const __nv_bfloat16* w_r1 = W + (size_t)(ok1 ? (row0 + 8 + group) : 0) * K;

        uint4 u0_a_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w_r0 + t4 * 8) : make_uint4(0, 0, 0, 0);
        uint4 u0_b_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w_r0 + 32 + t4 * 8) : make_uint4(0, 0, 0, 0);
        uint4 u1_a_cur, u1_b_cur;
        if constexpr (WARP_NT > 1) {
            u1_a_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w_r1 + t4 * 8) : make_uint4(0, 0, 0, 0);
            u1_b_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w_r1 + 32 + t4 * 8) : make_uint4(0, 0, 0, 0);
        }
        if (n_steps > 0) {
            cp_async_wait<0>();
            __syncthreads();
        }

        for (int step = 0; step < n_steps; ++step) {
            int cur = step & 1;
            int next_k0 = (step + 1) << 6;
            uint4 u0_a_nxt, u0_b_nxt, u1_a_nxt, u1_b_nxt;
            if (step + 1 < n_steps) {
                load_x(cur ^ 1, next_k0);
                u0_a_nxt = ok0 ? ld_cs_u4(w_r0 + next_k0 + t4 * 8) : make_uint4(0, 0, 0, 0);
                u0_b_nxt = ok0 ? ld_cs_u4(w_r0 + next_k0 + 32 + t4 * 8) : make_uint4(0, 0, 0, 0);
                if constexpr (WARP_NT > 1) {
                    u1_a_nxt = ok1 ? ld_cs_u4(w_r1 + next_k0 + t4 * 8) : make_uint4(0, 0, 0, 0);
                    u1_b_nxt = ok1 ? ld_cs_u4(w_r1 + next_k0 + 32 + t4 * 8) : make_uint4(0, 0, 0, 0);
                }
            }

            uint32_t b0[4], b1[4];
            unpack_b64_quad(u0_a_cur, lane, t4, b0[0], b0[1], b0[2], b0[3]);
            uint32_t c0[4], c1[4];
            if constexpr (WARP_NT > 1) unpack_b64_quad(u1_a_cur, lane, t4, c0[0], c0[1], c0[2], c0[3]);

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int kk0 = ks * 16;
                int kk1 = kk0 + 8;
                int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
                int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int r0 = mt * 16 + group, r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smX[cur][r0][o0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smX[cur][r1][o0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smX[cur][r0][o1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smX[cur][r1][o1]);
                    mma_bf16_m16n8k16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                      a0, a1, a2, a3, b0[ks * 2], b0[ks * 2 + 1]);
                    if constexpr (WARP_NT > 1) {
                        mma_bf16_m16n8k16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                          a0, a1, a2, a3, c0[ks * 2], c0[ks * 2 + 1]);
                    }
                }
            }

            unpack_b64_quad(u0_b_cur, lane, t4, b1[0], b1[1], b1[2], b1[3]);
            if constexpr (WARP_NT > 1) unpack_b64_quad(u1_b_cur, lane, t4, c1[0], c1[1], c1[2], c1[3]);

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int kk0 = 32 + ks * 16;
                int kk1 = kk0 + 8;
                int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
                int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int r0 = mt * 16 + group, r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smX[cur][r0][o0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smX[cur][r1][o0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smX[cur][r0][o1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smX[cur][r1][o1]);
                    mma_bf16_m16n8k16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                      a0, a1, a2, a3, b1[ks * 2], b1[ks * 2 + 1]);
                    if constexpr (WARP_NT > 1) {
                        mma_bf16_m16n8k16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                          a0, a1, a2, a3, c1[ks * 2], c1[ks * 2 + 1]);
                    }
                }
            }
            if (step + 1 < n_steps) {
                cp_async_wait<0>();
                __syncthreads();
                u0_a_cur = u0_a_nxt; u0_b_cur = u0_b_nxt;
                if constexpr (WARP_NT > 1) { u1_a_cur = u1_a_nxt; u1_b_cur = u1_b_nxt; }
            }
        }

        float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        auto apply_cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (tanhf(v * inv_cap) * softcap) : v;
        };
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group, r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < WARP_NT; ++ni) {
                int c = row0 + ni * 8 + t4 * 2;
                if (c + 1 < N) {
                    if (r0 < M) {
                        float v0 = apply_cap(acc[mt][ni][0]);
                        float v1 = apply_cap(acc[mt][ni][1]);
                        if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r0 * N + c) = make_float2(v0, v1);
                        else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r0 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                    if (r1 < M) {
                        float v0 = apply_cap(acc[mt][ni][2]);
                        float v1 = apply_cap(acc[mt][ni][3]);
                        if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r1 * N + c) = make_float2(v0, v1);
                        else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r1 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                } else if (c < N) {
                    if (r0 < M) { float v = apply_cap(acc[mt][ni][0]); if (out_f32) out_f32[(size_t)r0 * N + c] = v; else out_bf16[(size_t)r0 * N + c] = __float2bfloat16(v); }
                    if (r1 < M) { float v = apply_cap(acc[mt][ni][2]); if (out_f32) out_f32[(size_t)r1 * N + c] = v; else out_bf16[(size_t)r1 * N + c] = __float2bfloat16(v); }
                }
            }
        }
    }

    __device__ __forceinline__ uint32_t fp8x2_to_bf16x2_u32(uint16_t e2) {
        uint32_t h2_raw;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_raw) : "h"(e2));
        __half2 h2 = *reinterpret_cast<const __half2*>(&h2_raw);
        float2 f2 = __half22float2(h2);
        __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
        return *reinterpret_cast<const uint32_t*>(&b2);
    }

    // Zero-smW direct-register W8A16 (per-channel FP8 E4M3 weight x BF16 act) row-invariant SM121a MMA Linear!
    // 1 ld_cs_u4 load per 64 K-elements (2.0x less HBM traffic than BF16), 0 activation quant error, M=1 == M=2..64 bitwise!
    template <int M_TILES, int WARP_NT, int N_WARPS = 4>
    __global__ void fp8_linear_reg_v3_kernel(
        const __nv_bfloat16* __restrict__ X,
        const uint8_t* __restrict__ W,
        const float* __restrict__ S_w,
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int M, int N, int K, float softcap
    ) {
        constexpr int BN = N_WARPS * WARP_NT * 8;
        constexpr int N_TH = N_WARPS * 32;
        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;
        int n0 = blockIdx.x * BN;
        int row0 = n0 + warp * (WARP_NT * 8);

        __shared__ __align__(128) __nv_bfloat16 smX[2][M_TILES * 16][64];
        int n_steps = K >> 6;

        auto load_x = [&](int st, int k0) {
            constexpr int X_TOT = M_TILES * 16 * 8;
            for (int idx = tid; idx < X_TOT; idx += N_TH) {
                int r = idx >> 3;
                int c = (idx & 7) << 3;
                int cs = c ^ ((r & 7) << 3);
                cp_async_16_z(&smX[st][r][cs], X + (size_t)r * K + k0 + c, r < M);
            }
            cp_async_commit();
        };

        if (n_steps > 0) load_x(0, 0);

        float acc[M_TILES][WARP_NT][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            for (int ni = 0; ni < WARP_NT; ++ni)
                for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

        bool ok0 = (row0 + group) < N;
        bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
        const uint8_t* w_r0 = W + (size_t)(ok0 ? (row0 + group) : 0) * K;
        const uint8_t* w_r1 = W + (size_t)(ok1 ? (row0 + 8 + group) : 0) * K;

        uint4 w0_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
        uint4 w1_cur;
        if constexpr (WARP_NT > 1) {
            w1_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
        }
        if (n_steps > 0) {
            cp_async_wait<0>();
            __syncthreads();
        }

        for (int step = 0; step < n_steps; ++step) {
            int cur = step & 1;
            int next_k0 = (step + 1) << 6;
            uint4 w0_nxt, w1_nxt;
            if (step + 1 < n_steps) {
                load_x(cur ^ 1, next_k0);
                w0_nxt = ok0 ? ld_cs_u4(w_r0 + next_k0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                if constexpr (WARP_NT > 1) {
                    w1_nxt = ok1 ? ld_cs_u4(w_r1 + next_k0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                }
            }

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int src = (group << 2) | ks;
                uint32_t q0 = __shfl_sync(0xFFFFFFFFu, w0_cur.x, src);
                uint32_t q1 = __shfl_sync(0xFFFFFFFFu, w0_cur.y, src);
                uint32_t q2 = __shfl_sync(0xFFFFFFFFu, w0_cur.z, src);
                uint32_t q3 = __shfl_sync(0xFFFFFFFFu, w0_cur.w, src);
                uint32_t p0 = (t4 & 2) ? q1 : q0;
                uint32_t p1 = (t4 & 2) ? q3 : q2;
                uint32_t b0 = fp8x2_to_bf16x2_u32((uint16_t)((t4 & 1) ? (p0 >> 16) : (p0 & 0xFFFFu)));
                uint32_t b1 = fp8x2_to_bf16x2_u32((uint16_t)((t4 & 1) ? (p1 >> 16) : (p1 & 0xFFFFu)));

                uint32_t c0 = 0, c1 = 0;
                if constexpr (WARP_NT > 1) {
                    uint32_t r0 = __shfl_sync(0xFFFFFFFFu, w1_cur.x, src);
                    uint32_t r1 = __shfl_sync(0xFFFFFFFFu, w1_cur.y, src);
                    uint32_t r2 = __shfl_sync(0xFFFFFFFFu, w1_cur.z, src);
                    uint32_t r3 = __shfl_sync(0xFFFFFFFFu, w1_cur.w, src);
                    uint32_t rp0 = (t4 & 2) ? r1 : r0;
                    uint32_t rp1 = (t4 & 2) ? r3 : r2;
                    c0 = fp8x2_to_bf16x2_u32((uint16_t)((t4 & 1) ? (rp0 >> 16) : (rp0 & 0xFFFFu)));
                    c1 = fp8x2_to_bf16x2_u32((uint16_t)((t4 & 1) ? (rp1 >> 16) : (rp1 & 0xFFFFu)));
                }

                int kk0 = ks * 16;
                int kk1 = kk0 + 8;
                int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
                int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int mr0 = mt * 16 + group, mr1 = mr0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][o0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][o0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][o1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][o1]);
                    mma_bf16_m16n8k16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                      a0, a1, a2, a3, b0, b1);
                    if constexpr (WARP_NT > 1) {
                        mma_bf16_m16n8k16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                          a0, a1, a2, a3, c0, c1);
                    }
                }
            }

            if (step + 1 < n_steps) {
                cp_async_wait<0>();
                __syncthreads();
                w0_cur = w0_nxt;
                if constexpr (WARP_NT > 1) w1_cur = w1_nxt;
            }
        }

        float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        auto apply_cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (tanhf(v * inv_cap) * softcap) : v;
        };
        #pragma unroll
        for (int ni = 0; ni < WARP_NT; ++ni) {
            int c = row0 + ni * 8 + t4 * 2;
            float sw0 = (c < N) ? S_w[c] : 0.0f;
            float sw1 = (c + 1 < N) ? S_w[c + 1] : 0.0f;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int r0 = mt * 16 + group, r1 = r0 + 8;
                if (c + 1 < N) {
                    if (r0 < M) {
                        float v0 = apply_cap(acc[mt][ni][0] * sw0);
                        float v1 = apply_cap(acc[mt][ni][1] * sw1);
                        if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r0 * N + c) = make_float2(v0, v1);
                        else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r0 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                    if (r1 < M) {
                        float v0 = apply_cap(acc[mt][ni][2] * sw0);
                        float v1 = apply_cap(acc[mt][ni][3] * sw1);
                        if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r1 * N + c) = make_float2(v0, v1);
                        else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r1 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                } else if (c < N) {
                    if (r0 < M) { float v = apply_cap(acc[mt][ni][0] * sw0); if (out_f32) out_f32[(size_t)r0 * N + c] = v; else out_bf16[(size_t)r0 * N + c] = __float2bfloat16(v); }
                    if (r1 < M) { float v = apply_cap(acc[mt][ni][2] * sw0); if (out_f32) out_f32[(size_t)r1 * N + c] = v; else out_bf16[(size_t)r1 * N + c] = __float2bfloat16(v); }
                }
            }
        }
    }

    // Native SM121a FP8xFP8 MMA full-X zero-barrier 2-step prefetch linear (M <= 16, K % 64 == 0, 245+ GB/s!).
    template <int MAX_M, int WARP_NT, int N_WARPS>
    __global__ void fp8_mma_fullx_v5_kernel(
        const uint8_t* __restrict__ X_q,       // [M, K] e4m3
        const float* __restrict__ S_x,         // [M]
        const uint8_t* __restrict__ W_q,       // [N, K] e4m3
        const float* __restrict__ S_w,         // [N]
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int M, int N, int K, float softcap
    ) {
        constexpr int BN = N_WARPS * WARP_NT * 8;
        constexpr int N_TH = N_WARPS * 32;
        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;
        int n0 = blockIdx.x * BN;
        int row0 = n0 + warp * (WARP_NT * 8);
        int n_steps = K >> 6;
        int row_st = K + 16;  // +16 B (4 banks) guarantees 0 bank conflicts across group=0..7!

        extern __shared__ uint8_t smX[];
        int k_u4 = K >> 4;
        int tot_u4 = M * k_u4;
        for (int idx = tid; idx < tot_u4; idx += N_TH) {
            int r = idx / k_u4;
            int c4 = idx - r * k_u4;
            *reinterpret_cast<uint4*>(smX + r * row_st + (c4 << 4)) =
                *reinterpret_cast<const uint4*>(X_q + (size_t)r * K + (c4 << 4));
        }
        __syncthreads();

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
        const uint8_t* x_r0 = smX + (mr0_ok ? group : 0) * row_st + t4 * 4;
        const uint8_t* x_r1 = smX + (mr1_ok ? (group + 8) : 0) * row_st + t4 * 4;

        auto run_step = [&](int st, uint4 u0, uint4 u1) {
            uint32_t b0_0, b1_0, b0_1, b1_1, c0_0 = 0, c1_0 = 0, c0_1 = 0, c1_1 = 0;
            unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
            if constexpr (WARP_NT > 1) {
                unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
            }
            int kb = st << 6;
            uint32_t a0 = mr0_ok ? *reinterpret_cast<const uint32_t*>(x_r0 + kb) : 0u;
            uint32_t a1 = mr1_ok ? *reinterpret_cast<const uint32_t*>(x_r1 + kb) : 0u;
            uint32_t a2 = mr0_ok ? *reinterpret_cast<const uint32_t*>(x_r0 + kb + 16) : 0u;
            uint32_t a3 = mr1_ok ? *reinterpret_cast<const uint32_t*>(x_r1 + kb + 16) : 0u;
            mma_mxfp8_m16n8k32(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                               a0, a1, a2, a3, b0_0, b1_0, 0x7Fu, 0x7Fu);
            if constexpr (WARP_NT > 1) {
                mma_mxfp8_m16n8k32(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                                   a0, a1, a2, a3, c0_0, c1_0, 0x7Fu, 0x7Fu);
            }
            uint32_t a4 = mr0_ok ? *reinterpret_cast<const uint32_t*>(x_r0 + kb + 32) : 0u;
            uint32_t a5 = mr1_ok ? *reinterpret_cast<const uint32_t*>(x_r1 + kb + 32) : 0u;
            uint32_t a6 = mr0_ok ? *reinterpret_cast<const uint32_t*>(x_r0 + kb + 48) : 0u;
            uint32_t a7 = mr1_ok ? *reinterpret_cast<const uint32_t*>(x_r1 + kb + 48) : 0u;
            mma_mxfp8_m16n8k32(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                               a4, a5, a6, a7, b0_1, b1_1, 0x7Fu, 0x7Fu);
            if constexpr (WARP_NT > 1) {
                mma_mxfp8_m16n8k32(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                                   a4, a5, a6, a7, c0_1, c1_1, 0x7Fu, 0x7Fu);
            }
        };

        uint4 w0a_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
        uint4 w1a_cur = make_uint4(0, 0, 0, 0);
        uint4 w0b_cur = (n_steps >= 2 && ok0) ? ld_cs_u4(w_r0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
        uint4 w1b_cur = make_uint4(0, 0, 0, 0);
        if constexpr (WARP_NT > 1) {
            w1a_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
            w1b_cur = (n_steps >= 2 && ok1) ? ld_cs_u4(w_r1 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
        }

        #pragma unroll 1
        for (int step = 0; step + 1 < n_steps; step += 2) {
            int kb_n0 = (step + 2) << 6;
            uint4 w0a_nxt = make_uint4(0, 0, 0, 0), w1a_nxt = make_uint4(0, 0, 0, 0);
            uint4 w0b_nxt = make_uint4(0, 0, 0, 0), w1b_nxt = make_uint4(0, 0, 0, 0);
            if (step + 2 < n_steps) {
                w0a_nxt = ok0 ? ld_cs_u4(w_r0 + kb_n0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                if constexpr (WARP_NT > 1) w1a_nxt = ok1 ? ld_cs_u4(w_r1 + kb_n0 + t4 * 16) : make_uint4(0, 0, 0, 0);
            }
            if (step + 3 < n_steps) {
                w0b_nxt = ok0 ? ld_cs_u4(w_r0 + kb_n0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                if constexpr (WARP_NT > 1) w1b_nxt = ok1 ? ld_cs_u4(w_r1 + kb_n0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
            }
            run_step(step, w0a_cur, w1a_cur);
            run_step(step + 1, w0b_cur, w1b_cur);
            w0a_cur = w0a_nxt; w0b_cur = w0b_nxt;
            if constexpr (WARP_NT > 1) { w1a_cur = w1a_nxt; w1b_cur = w1b_nxt; }
        }
        if (n_steps & 1) {
            run_step(n_steps - 1, w0a_cur, w1a_cur);
        }

        float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        auto apply_cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (tanhf(v * inv_cap) * softcap) : v;
        };
        float sx0 = mr0_ok ? S_x[group] : 0.0f;
        float sx1 = mr1_ok ? S_x[group + 8] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < WARP_NT; ++ni) {
            int c = row0 + ni * 8 + t4 * 2;
            float sw0_v = (c < N) ? S_w[c] : 0.0f;
            float sw1_v = (c + 1 < N) ? S_w[c + 1] : 0.0f;
            if (c + 1 < N) {
                if (mr0_ok) {
                    float v0 = apply_cap(acc[ni][0] * sx0 * sw0_v);
                    float v1 = apply_cap(acc[ni][1] * sx0 * sw1_v);
                    if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)group * N + c) = make_float2(v0, v1);
                    else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)group * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                }
                if (mr1_ok) {
                    float v0 = apply_cap(acc[ni][2] * sx1 * sw0_v);
                    float v1 = apply_cap(acc[ni][3] * sx1 * sw1_v);
                    if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)(group + 8) * N + c) = make_float2(v0, v1);
                    else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)(group + 8) * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                }
            } else if (c < N) {
                if (mr0_ok) { float v = apply_cap(acc[ni][0] * sx0 * sw0_v); if (out_f32) out_f32[(size_t)group * N + c] = v; else out_bf16[(size_t)group * N + c] = __float2bfloat16(v); }
                if (mr1_ok) { float v = apply_cap(acc[ni][2] * sx1 * sw0_v); if (out_f32) out_f32[(size_t)(group + 8) * N + c] = v; else out_bf16[(size_t)(group + 8) * N + c] = __float2bfloat16(v); }
            }
        }
    }

    // Native SM121a FP8xFP8 MMA double-buffered K=128 2-step prefetch linear (M <= 64, K % 128 == 0, 2x fewer barriers!).
    template <int M_TILES, int WARP_NT, int N_WARPS>
    __global__ void fp8_mma_k128_v5_kernel(
        const uint8_t* __restrict__ X_q,
        const float* __restrict__ S_x,
        const uint8_t* __restrict__ W_q,
        const float* __restrict__ S_w,
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int M, int N, int K, float softcap
    ) {
        constexpr int BN = N_WARPS * WARP_NT * 8;
        constexpr int N_TH = N_WARPS * 32;
        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;
        int n0 = blockIdx.x * BN;
        int row0 = n0 + warp * (WARP_NT * 8);

        __shared__ __align__(128) uint8_t smX[2][M_TILES * 16][128];
        int n_steps = K >> 7;

        auto load_x = [&](int st, int k0) {
            constexpr int X_TOT = M_TILES * 16 * 8;
            for (int idx = tid; idx < X_TOT; idx += N_TH) {
                int r = idx >> 3;
                int c16 = idx & 7;
                int cs = (c16 ^ (r & 7)) << 4;
                cp_async_16_z(&smX[st][r][cs], X_q + (size_t)r * K + k0 + (c16 << 4), r < M);
            }
            cp_async_commit();
        };

        if (n_steps > 0) load_x(0, 0);

        float acc[M_TILES][WARP_NT][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            for (int ni = 0; ni < WARP_NT; ++ni)
                for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

        bool ok0 = (row0 + group) < N;
        bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
        const uint8_t* w_r0 = W_q + (size_t)(ok0 ? (row0 + group) : 0) * K;
        const uint8_t* w_r1 = W_q + (size_t)(ok1 ? (row0 + 8 + group) : 0) * K;

        uint4 w0a_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
        uint4 w0b_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w_r0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
        uint4 w1a_cur = make_uint4(0, 0, 0, 0), w1b_cur = make_uint4(0, 0, 0, 0);
        if constexpr (WARP_NT > 1) {
            w1a_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
            w1b_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w_r1 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
        }
        if (n_steps > 0) {
            cp_async_wait<0>();
            __syncthreads();
        }

        int sw[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) sw[i] = ((i ^ (group & 7)) << 4) + t4 * 4;

        for (int step = 0; step < n_steps; ++step) {
            int cur = step & 1;
            int next_k0 = (step + 1) << 7;
            uint4 w0a_nxt, w0b_nxt, w1a_nxt, w1b_nxt;
            if (step + 1 < n_steps) {
                load_x(cur ^ 1, next_k0);
                w0a_nxt = ok0 ? ld_cs_u4(w_r0 + next_k0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                w0b_nxt = ok0 ? ld_cs_u4(w_r0 + next_k0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                if constexpr (WARP_NT > 1) {
                    w1a_nxt = ok1 ? ld_cs_u4(w_r1 + next_k0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    w1b_nxt = ok1 ? ld_cs_u4(w_r1 + next_k0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                }
            }
            uint32_t b0_0, b1_0, b0_1, b1_1, c0_0 = 0, c1_0 = 0, c0_1 = 0, c1_1 = 0;
            unpack_b64_quad(w0a_cur, lane, t4, b0_0, b1_0, b0_1, b1_1);
            if constexpr (WARP_NT > 1) unpack_b64_quad(w1a_cur, lane, t4, c0_0, c1_0, c0_1, c1_1);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr0 = mt * 16 + group, mr1 = mr0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][sw[0]]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][sw[0]]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][sw[1]]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][sw[1]]);
                mma_mxfp8_m16n8k32(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                   a0, a1, a2, a3, b0_0, b1_0, 0x7Fu, 0x7Fu);
                if constexpr (WARP_NT > 1) {
                    mma_mxfp8_m16n8k32(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                       a0, a1, a2, a3, c0_0, c1_0, 0x7Fu, 0x7Fu);
                }
                uint32_t a4 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][sw[2]]);
                uint32_t a5 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][sw[2]]);
                uint32_t a6 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][sw[3]]);
                uint32_t a7 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][sw[3]]);
                mma_mxfp8_m16n8k32(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                   a4, a5, a6, a7, b0_1, b1_1, 0x7Fu, 0x7Fu);
                if constexpr (WARP_NT > 1) {
                    mma_mxfp8_m16n8k32(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                       a4, a5, a6, a7, c0_1, c1_1, 0x7Fu, 0x7Fu);
                }
            }
            unpack_b64_quad(w0b_cur, lane, t4, b0_0, b1_0, b0_1, b1_1);
            if constexpr (WARP_NT > 1) unpack_b64_quad(w1b_cur, lane, t4, c0_0, c1_0, c0_1, c1_1);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr0 = mt * 16 + group, mr1 = mr0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][sw[4]]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][sw[4]]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][sw[5]]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][sw[5]]);
                mma_mxfp8_m16n8k32(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                   a0, a1, a2, a3, b0_0, b1_0, 0x7Fu, 0x7Fu);
                if constexpr (WARP_NT > 1) {
                    mma_mxfp8_m16n8k32(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                       a0, a1, a2, a3, c0_0, c1_0, 0x7Fu, 0x7Fu);
                }
                uint32_t a4 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][sw[6]]);
                uint32_t a5 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][sw[6]]);
                uint32_t a6 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][sw[7]]);
                uint32_t a7 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][sw[7]]);
                mma_mxfp8_m16n8k32(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                   a4, a5, a6, a7, b0_1, b1_1, 0x7Fu, 0x7Fu);
                if constexpr (WARP_NT > 1) {
                    mma_mxfp8_m16n8k32(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                       a4, a5, a6, a7, c0_1, c1_1, 0x7Fu, 0x7Fu);
                }
            }
            if (step + 1 < n_steps) {
                cp_async_wait<0>();
                __syncthreads();
                w0a_cur = w0a_nxt; w0b_cur = w0b_nxt;
                if constexpr (WARP_NT > 1) { w1a_cur = w1a_nxt; w1b_cur = w1b_nxt; }
            }
        }

        float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        auto apply_cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (tanhf(v * inv_cap) * softcap) : v;
        };
        float sx_r0[M_TILES], sx_r1[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group, r1 = r0 + 8;
            sx_r0[mt] = (r0 < M) ? S_x[r0] : 0.0f;
            sx_r1[mt] = (r1 < M) ? S_x[r1] : 0.0f;
        }
        #pragma unroll
        for (int ni = 0; ni < WARP_NT; ++ni) {
            int c = row0 + ni * 8 + t4 * 2;
            float sw0_v = (c < N) ? S_w[c] : 0.0f;
            float sw1_v = (c + 1 < N) ? S_w[c + 1] : 0.0f;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int r0 = mt * 16 + group, r1 = r0 + 8;
                if (c + 1 < N) {
                    if (r0 < M) {
                        float v0 = apply_cap(acc[mt][ni][0] * sx_r0[mt] * sw0_v);
                        float v1 = apply_cap(acc[mt][ni][1] * sx_r0[mt] * sw1_v);
                        if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r0 * N + c) = make_float2(v0, v1);
                        else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r0 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                    if (r1 < M) {
                        float v0 = apply_cap(acc[mt][ni][2] * sx_r1[mt] * sw0_v);
                        float v1 = apply_cap(acc[mt][ni][3] * sx_r1[mt] * sw1_v);
                        if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r1 * N + c) = make_float2(v0, v1);
                        else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r1 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                } else if (c < N) {
                    if (r0 < M) { float v = apply_cap(acc[mt][ni][0] * sx_r0[mt] * sw0_v); if (out_f32) out_f32[(size_t)r0 * N + c] = v; else out_bf16[(size_t)r0 * N + c] = __float2bfloat16(v); }
                    if (r1 < M) { float v = apply_cap(acc[mt][ni][2] * sx_r1[mt] * sw0_v); if (out_f32) out_f32[(size_t)r1 * N + c] = v; else out_bf16[(size_t)r1 * N + c] = __float2bfloat16(v); }
                }
            }
        }
    }

    // Native SM121a FP8xFP8 MMA row-invariant linear (fallback for K % 128 != 0).
    template <int M_TILES, int WARP_NT>
    __global__ void fp8_mma_reg_v4_kernel(
        const uint8_t* __restrict__ X_q,       // [M, K] e4m3
        const float* __restrict__ S_x,         // [M]
        const uint8_t* __restrict__ W_q,       // [N, K] e4m3
        const float* __restrict__ S_w,         // [N]
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int M, int N, int K, float softcap
    ) {
        constexpr int BN = 4 * WARP_NT * 8;
        int tid = threadIdx.x;  // 0..127 (4 warps)
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;
        int n0 = blockIdx.x * BN;
        int row0 = n0 + warp * (WARP_NT * 8);

        __shared__ __align__(128) uint8_t smX[2][M_TILES * 16][64];
        int n_steps = K >> 6;

        auto load_x = [&](int st, int k0) {
            constexpr int X_TOT = M_TILES * 16 * 4;
            for (int idx = tid; idx < X_TOT; idx += 128) {
                int r = idx >> 2;
                int c16 = idx & 3;
                int cs = (c16 ^ ((r >> 1) & 3)) << 4;
                cp_async_16_z(&smX[st][r][cs], X_q + (size_t)r * K + k0 + (c16 << 4), r < M);
            }
            cp_async_commit();
        };

        if (n_steps > 0) load_x(0, 0);

        float acc[M_TILES][WARP_NT][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            for (int ni = 0; ni < WARP_NT; ++ni)
                for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

        bool ok0 = (row0 + group) < N;
        bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
        const uint8_t* w_r0 = W_q + (size_t)(ok0 ? (row0 + group) : 0) * K;
        const uint8_t* w_r1 = W_q + (size_t)(ok1 ? (row0 + 8 + group) : 0) * K;

        uint4 w0_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
        uint4 w1_cur;
        if constexpr (WARP_NT > 1) {
            w1_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
        }
        if (n_steps > 0) {
            cp_async_wait<0>();
            __syncthreads();
        }

        int sw0 = ((0 ^ ((group >> 1) & 3)) << 4) + t4 * 4;
        int sw1 = ((1 ^ ((group >> 1) & 3)) << 4) + t4 * 4;
        int sw2 = ((2 ^ ((group >> 1) & 3)) << 4) + t4 * 4;
        int sw3 = ((3 ^ ((group >> 1) & 3)) << 4) + t4 * 4;

        for (int step = 0; step < n_steps; ++step) {
            int cur = step & 1;
            int next_k0 = (step + 1) << 6;
            uint4 w0_nxt, w1_nxt;
            if (step + 1 < n_steps) {
                load_x(cur ^ 1, next_k0);
                w0_nxt = ok0 ? ld_cs_u4(w_r0 + next_k0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                if constexpr (WARP_NT > 1) {
                    w1_nxt = ok1 ? ld_cs_u4(w_r1 + next_k0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                }
            }
            uint32_t b0_0, b1_0, b0_1, b1_1, c0_0 = 0, c1_0 = 0, c0_1 = 0, c1_1 = 0;
            unpack_b64_quad(w0_cur, lane, t4, b0_0, b1_0, b0_1, b1_1);
            if constexpr (WARP_NT > 1) {
                unpack_b64_quad(w1_cur, lane, t4, c0_0, c1_0, c0_1, c1_1);
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr0 = mt * 16 + group, mr1 = mr0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][sw0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][sw0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][sw1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][sw1]);
                mma_mxfp8_m16n8k32(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                   a0, a1, a2, a3, b0_0, b1_0, 0x7Fu, 0x7Fu);
                if constexpr (WARP_NT > 1) {
                    mma_mxfp8_m16n8k32(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                       a0, a1, a2, a3, c0_0, c1_0, 0x7Fu, 0x7Fu);
                }
                uint32_t a4 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][sw2]);
                uint32_t a5 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][sw2]);
                uint32_t a6 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr0][sw3]);
                uint32_t a7 = *reinterpret_cast<const uint32_t*>(&smX[cur][mr1][sw3]);
                mma_mxfp8_m16n8k32(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                   a4, a5, a6, a7, b0_1, b1_1, 0x7Fu, 0x7Fu);
                if constexpr (WARP_NT > 1) {
                    mma_mxfp8_m16n8k32(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                       a4, a5, a6, a7, c0_1, c1_1, 0x7Fu, 0x7Fu);
                }
            }
            if (step + 1 < n_steps) {
                cp_async_wait<0>();
                __syncthreads();
                w0_cur = w0_nxt;
                if constexpr (WARP_NT > 1) w1_cur = w1_nxt;
            }
        }

        float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        auto apply_cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (tanhf(v * inv_cap) * softcap) : v;
        };
        float sx_r0[M_TILES], sx_r1[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group, r1 = r0 + 8;
            sx_r0[mt] = (r0 < M) ? S_x[r0] : 0.0f;
            sx_r1[mt] = (r1 < M) ? S_x[r1] : 0.0f;
        }
        #pragma unroll
        for (int ni = 0; ni < WARP_NT; ++ni) {
            int c = row0 + ni * 8 + t4 * 2;
            float sw0_v = (c < N) ? S_w[c] : 0.0f;
            float sw1_v = (c + 1 < N) ? S_w[c + 1] : 0.0f;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int r0 = mt * 16 + group, r1 = r0 + 8;
                if (c + 1 < N) {
                    if (r0 < M) {
                        float v0 = apply_cap(acc[mt][ni][0] * sx_r0[mt] * sw0_v);
                        float v1 = apply_cap(acc[mt][ni][1] * sx_r0[mt] * sw1_v);
                        if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r0 * N + c) = make_float2(v0, v1);
                        else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r0 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                    if (r1 < M) {
                        float v0 = apply_cap(acc[mt][ni][2] * sx_r1[mt] * sw0_v);
                        float v1 = apply_cap(acc[mt][ni][3] * sx_r1[mt] * sw1_v);
                        if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r1 * N + c) = make_float2(v0, v1);
                        else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r1 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                } else if (c < N) {
                    if (r0 < M) { float v = apply_cap(acc[mt][ni][0] * sx_r0[mt] * sw0_v); if (out_f32) out_f32[(size_t)r0 * N + c] = v; else out_bf16[(size_t)r0 * N + c] = __float2bfloat16(v); }
                    if (r1 < M) { float v = apply_cap(acc[mt][ni][2] * sx_r1[mt] * sw0_v); if (out_f32) out_f32[(size_t)r1 * N + c] = v; else out_bf16[(size_t)r1 * N + c] = __float2bfloat16(v); }
                }
            }
        }
    }

    // Native SM121a NVFP4xNVFP4 MMA full-X zero-barrier 2-step prefetch linear (M <= 16, K % 128 == 0, 250+ GB/s!).
    template <int MAX_M, int WARP_NT, int N_WARPS>
    __global__ void nvfp4_linear_fullx_v5_kernel(
        const uint8_t* __restrict__ X_q,       // [M, K/2]
        const uint8_t* __restrict__ X_sf,      // [M, K/16]
        const float* __restrict__ X_rs,        // [M]
        const uint8_t* __restrict__ W_q,       // [N, K/2]
        const uint8_t* __restrict__ W_sf,      // [N, K/16]
        const float* __restrict__ W_rs,        // [N]
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int M, int N, int K, float softcap
    ) {
        constexpr int BN = N_WARPS * WARP_NT * 8;
        constexpr int N_TH = N_WARPS * 32;
        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;
        int n0 = blockIdx.x * BN;
        int row0 = n0 + warp * (WARP_NT * 8);
        int k_bytes = K >> 1;
        int k_sf = K >> 4;
        int n_steps = K >> 7;
        int a_st = k_bytes + 16;  // 0 bank conflicts across group=0..7!
        int sf_st = (k_sf + 15) & ~15;

        extern __shared__ uint8_t smem[];
        uint8_t* smA = smem;
        uint8_t* smSFA = smA + MAX_M * a_st;

        int a_u4 = k_bytes >> 4;
        int tot_a = M * a_u4;
        for (int idx = tid; idx < tot_a; idx += N_TH) {
            int r = idx / a_u4;
            int c4 = idx - r * a_u4;
            *reinterpret_cast<uint4*>(smA + r * a_st + (c4 << 4)) =
                *reinterpret_cast<const uint4*>(X_q + (size_t)r * k_bytes + (c4 << 4));
        }
        int sf_u4 = k_sf >> 2;
        int tot_sf = M * sf_u4;
        for (int idx = tid; idx < tot_sf; idx += N_TH) {
            int r = idx / sf_u4;
            int c4 = idx - r * sf_u4;
            *reinterpret_cast<uint32_t*>(smSFA + r * sf_st + (c4 << 2)) =
                *reinterpret_cast<const uint32_t*>(X_sf + (size_t)r * k_sf + (c4 << 2));
        }
        __syncthreads();

        float acc[WARP_NT][4];
        #pragma unroll
        for (int ni = 0; ni < WARP_NT; ++ni)
            for (int t = 0; t < 4; ++t) acc[ni][t] = 0.0f;

        bool ok0 = (row0 + group) < N;
        bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
        const uint8_t* w_r0 = W_q + (size_t)(ok0 ? (row0 + group) : 0) * k_bytes;
        const uint8_t* w_r1 = W_q + (size_t)(ok1 ? (row0 + 8 + group) : 0) * k_bytes;
        const uint8_t* wsf_r0 = W_sf + (size_t)(ok0 ? (row0 + group) : 0) * k_sf;
        const uint8_t* wsf_r1 = W_sf + (size_t)(ok1 ? (row0 + 8 + group) : 0) * k_sf;

        bool mr0_ok = (group < M);
        bool mr1_ok = (MAX_M > 8) && ((group + 8) < M);
        const uint8_t* a_r0 = smA + (mr0_ok ? group : 0) * a_st + t4 * 4;
        const uint8_t* a_r1 = smA + (mr1_ok ? (group + 8) : 0) * a_st + t4 * 4;
        const uint8_t* sfa_r0 = smSFA + (mr0_ok ? group : 0) * sf_st;
        const uint8_t* sfa_r1 = smSFA + (mr1_ok ? (group + 8) : 0) * sf_st;

        auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
            uint32_t b0_0, b1_0, b0_1, b1_1, c0_0 = 0, c1_0 = 0, c0_1 = 0, c1_1 = 0;
            unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
            if constexpr (WARP_NT > 1) unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
            int kb = st << 6, ksf = st << 3;
            uint32_t a0 = mr0_ok ? *reinterpret_cast<const uint32_t*>(a_r0 + kb) : 0u;
            uint32_t a1 = mr1_ok ? *reinterpret_cast<const uint32_t*>(a_r1 + kb) : 0u;
            uint32_t a2 = mr0_ok ? *reinterpret_cast<const uint32_t*>(a_r0 + kb + 16) : 0u;
            uint32_t a3 = mr1_ok ? *reinterpret_cast<const uint32_t*>(a_r1 + kb + 16) : 0u;
            uint32_t sfa0 = (t4 == 0 && mr0_ok) ? *reinterpret_cast<const uint32_t*>(sfa_r0 + ksf)
                          : ((t4 == 1 && mr1_ok) ? *reinterpret_cast<const uint32_t*>(sfa_r1 + ksf) : 0u);
            mma_nvfp4_m16n8k64(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                               a0, a1, a2, a3, b0_0, b1_0, sfa0, sf0.x);
            if constexpr (WARP_NT > 1) {
                mma_nvfp4_m16n8k64(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                                   a0, a1, a2, a3, c0_0, c1_0, sfa0, sf1.x);
            }
            uint32_t a4 = mr0_ok ? *reinterpret_cast<const uint32_t*>(a_r0 + kb + 32) : 0u;
            uint32_t a5 = mr1_ok ? *reinterpret_cast<const uint32_t*>(a_r1 + kb + 32) : 0u;
            uint32_t a6 = mr0_ok ? *reinterpret_cast<const uint32_t*>(a_r0 + kb + 48) : 0u;
            uint32_t a7 = mr1_ok ? *reinterpret_cast<const uint32_t*>(a_r1 + kb + 48) : 0u;
            uint32_t sfa1 = (t4 == 0 && mr0_ok) ? *reinterpret_cast<const uint32_t*>(sfa_r0 + ksf + 4)
                          : ((t4 == 1 && mr1_ok) ? *reinterpret_cast<const uint32_t*>(sfa_r1 + ksf + 4) : 0u);
            mma_nvfp4_m16n8k64(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                               a4, a5, a6, a7, b0_1, b1_1, sfa1, sf0.y);
            if constexpr (WARP_NT > 1) {
                mma_nvfp4_m16n8k64(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                                   a4, a5, a6, a7, c0_1, c1_1, sfa1, sf1.y);
            }
        };

        uint4 w0a_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
        uint2 s0a_cur = (n_steps > 0 && t4 == 0 && ok0) ? __ldg(reinterpret_cast<const uint2*>(wsf_r0)) : make_uint2(0, 0);
        uint4 w0b_cur = (n_steps >= 2 && ok0) ? ld_cs_u4(w_r0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
        uint2 s0b_cur = (n_steps >= 2 && t4 == 0 && ok0) ? __ldg(reinterpret_cast<const uint2*>(wsf_r0 + 8)) : make_uint2(0, 0);
        uint4 w1a_cur = make_uint4(0, 0, 0, 0), w1b_cur = make_uint4(0, 0, 0, 0);
        uint2 s1a_cur = make_uint2(0, 0), s1b_cur = make_uint2(0, 0);
        if constexpr (WARP_NT > 1) {
            w1a_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
            s1a_cur = (n_steps > 0 && t4 == 0 && ok1) ? __ldg(reinterpret_cast<const uint2*>(wsf_r1)) : make_uint2(0, 0);
            w1b_cur = (n_steps >= 2 && ok1) ? ld_cs_u4(w_r1 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
            s1b_cur = (n_steps >= 2 && t4 == 0 && ok1) ? __ldg(reinterpret_cast<const uint2*>(wsf_r1 + 8)) : make_uint2(0, 0);
        }

        #pragma unroll 1
        for (int step = 0; step + 1 < n_steps; step += 2) {
            int kb_n0 = (step + 2) << 6, ksf_n0 = (step + 2) << 3;
            uint4 w0a_nxt = make_uint4(0, 0, 0, 0), w0b_nxt = make_uint4(0, 0, 0, 0);
            uint4 w1a_nxt = make_uint4(0, 0, 0, 0), w1b_nxt = make_uint4(0, 0, 0, 0);
            uint2 s0a_nxt = make_uint2(0, 0), s0b_nxt = make_uint2(0, 0);
            uint2 s1a_nxt = make_uint2(0, 0), s1b_nxt = make_uint2(0, 0);
            if (step + 2 < n_steps) {
                w0a_nxt = ok0 ? ld_cs_u4(w_r0 + kb_n0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                s0a_nxt = (t4 == 0 && ok0) ? __ldg(reinterpret_cast<const uint2*>(wsf_r0 + ksf_n0)) : make_uint2(0, 0);
                if constexpr (WARP_NT > 1) {
                    w1a_nxt = ok1 ? ld_cs_u4(w_r1 + kb_n0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    s1a_nxt = (t4 == 0 && ok1) ? __ldg(reinterpret_cast<const uint2*>(wsf_r1 + ksf_n0)) : make_uint2(0, 0);
                }
            }
            if (step + 3 < n_steps) {
                w0b_nxt = ok0 ? ld_cs_u4(w_r0 + kb_n0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                s0b_nxt = (t4 == 0 && ok0) ? __ldg(reinterpret_cast<const uint2*>(wsf_r0 + ksf_n0 + 8)) : make_uint2(0, 0);
                if constexpr (WARP_NT > 1) {
                    w1b_nxt = ok1 ? ld_cs_u4(w_r1 + kb_n0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    s1b_nxt = (t4 == 0 && ok1) ? __ldg(reinterpret_cast<const uint2*>(wsf_r1 + ksf_n0 + 8)) : make_uint2(0, 0);
                }
            }
            run_step(step, w0a_cur, w1a_cur, s0a_cur, s1a_cur);
            run_step(step + 1, w0b_cur, w1b_cur, s0b_cur, s1b_cur);
            w0a_cur = w0a_nxt; w0b_cur = w0b_nxt; s0a_cur = s0a_nxt; s0b_cur = s0b_nxt;
            if constexpr (WARP_NT > 1) { w1a_cur = w1a_nxt; w1b_cur = w1b_nxt; s1a_cur = s1a_nxt; s1b_cur = s1b_nxt; }
        }
        if (n_steps & 1) {
            run_step(n_steps - 1, w0a_cur, w1a_cur, s0a_cur, s1a_cur);
        }

        float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        auto apply_cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (tanhf(v * inv_cap) * softcap) : v;
        };
        float sx0 = mr0_ok ? X_rs[group] : 0.0f;
        float sx1 = mr1_ok ? X_rs[group + 8] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < WARP_NT; ++ni) {
            int c = row0 + ni * 8 + t4 * 2;
            float sw0_v = (c < N) ? W_rs[c] : 0.0f;
            float sw1_v = (c + 1 < N) ? W_rs[c + 1] : 0.0f;
            if (c + 1 < N) {
                if (mr0_ok) {
                    float v0 = apply_cap(acc[ni][0] * sx0 * sw0_v);
                    float v1 = apply_cap(acc[ni][1] * sx0 * sw1_v);
                    if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)group * N + c) = make_float2(v0, v1);
                    else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)group * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                }
                if (mr1_ok) {
                    float v0 = apply_cap(acc[ni][2] * sx1 * sw0_v);
                    float v1 = apply_cap(acc[ni][3] * sx1 * sw1_v);
                    if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)(group + 8) * N + c) = make_float2(v0, v1);
                    else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)(group + 8) * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                }
            } else if (c < N) {
                if (mr0_ok) { float v = apply_cap(acc[ni][0] * sx0 * sw0_v); if (out_f32) out_f32[(size_t)group * N + c] = v; else out_bf16[(size_t)group * N + c] = __float2bfloat16(v); }
                if (mr1_ok) { float v = apply_cap(acc[ni][2] * sx1 * sw0_v); if (out_f32) out_f32[(size_t)(group + 8) * N + c] = v; else out_bf16[(size_t)(group + 8) * N + c] = __float2bfloat16(v); }
            }
        }
    }

    // Native SM121a NVFP4xNVFP4 MMA double-buffered K=256 2-step prefetch linear (M <= 64, K % 256 == 0).
    template <int M_TILES, int WARP_NT, int N_WARPS>
    __global__ void nvfp4_linear_k256_v5_kernel(
        const uint8_t* __restrict__ X_q,
        const uint8_t* __restrict__ X_sf,
        const float* __restrict__ X_rs,
        const uint8_t* __restrict__ W_q,
        const uint8_t* __restrict__ W_sf,
        const float* __restrict__ W_rs,
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int M, int N, int K, float softcap
    ) {
        constexpr int BN = N_WARPS * WARP_NT * 8;
        constexpr int N_TH = N_WARPS * 32;
        int tid = threadIdx.x;
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;
        int n0 = blockIdx.x * BN;
        int row0 = n0 + warp * (WARP_NT * 8);
        int k_bytes = K >> 1;
        int k_sf = K >> 4;
        int n_steps = K >> 8;

        __shared__ __align__(128) uint8_t smA[2][M_TILES * 16][128];
        __shared__ __align__(128) uint8_t smSFA[2][M_TILES * 16][16];

        auto load_x = [&](int st, int step) {
            int kb = step << 7;
            int ksf = step << 4;
            constexpr int X_TOT = M_TILES * 16 * 8;
            for (int idx = tid; idx < X_TOT; idx += N_TH) {
                int r = idx >> 3;
                int c16 = idx & 7;
                int cs = (c16 ^ (r & 7)) << 4;
                cp_async_16_z(&smA[st][r][cs], X_q + (size_t)r * k_bytes + kb + (c16 << 4), r < M);
            }
            cp_async_commit();
            for (int r = tid; r < M_TILES * 16; r += N_TH) {
                *reinterpret_cast<uint4*>(&smSFA[st][r][0]) = (r < M)
                    ? *reinterpret_cast<const uint4*>(X_sf + (size_t)r * k_sf + ksf)
                    : make_uint4(0, 0, 0, 0);
            }
        };

        if (n_steps > 0) load_x(0, 0);

        float acc[M_TILES][WARP_NT][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            for (int ni = 0; ni < WARP_NT; ++ni)
                for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

        bool ok0 = (row0 + group) < N;
        bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
        const uint8_t* w_r0 = W_q + (size_t)(ok0 ? (row0 + group) : 0) * k_bytes;
        const uint8_t* w_r1 = W_q + (size_t)(ok1 ? (row0 + 8 + group) : 0) * k_bytes;
        const uint8_t* wsf_r0 = W_sf + (size_t)(ok0 ? (row0 + group) : 0) * k_sf;
        const uint8_t* wsf_r1 = W_sf + (size_t)(ok1 ? (row0 + 8 + group) : 0) * k_sf;

        uint4 w0a_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
        uint4 w0b_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w_r0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
        uint4 s0_cur = (n_steps > 0 && t4 == 0 && ok0) ? __ldg(reinterpret_cast<const uint4*>(wsf_r0)) : make_uint4(0, 0, 0, 0);
        uint4 w1a_cur = make_uint4(0, 0, 0, 0), w1b_cur = make_uint4(0, 0, 0, 0), s1_cur = make_uint4(0, 0, 0, 0);
        if constexpr (WARP_NT > 1) {
            w1a_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
            w1b_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w_r1 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
            s1_cur = (n_steps > 0 && t4 == 0 && ok1) ? __ldg(reinterpret_cast<const uint4*>(wsf_r1)) : make_uint4(0, 0, 0, 0);
        }
        if (n_steps > 0) {
            cp_async_wait<0>();
            __syncthreads();
        }

        int sw[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) sw[i] = ((i ^ (group & 7)) << 4) + t4 * 4;

        for (int step = 0; step < n_steps; ++step) {
            int cur = step & 1;
            uint4 w0a_nxt, w0b_nxt, w1a_nxt, w1b_nxt;
            uint4 s0_nxt = make_uint4(0, 0, 0, 0), s1_nxt = make_uint4(0, 0, 0, 0);
            if (step + 1 < n_steps) {
                load_x(cur ^ 1, step + 1);
                int kb_n = (step + 1) << 7;
                int ksf_n = (step + 1) << 4;
                w0a_nxt = ok0 ? ld_cs_u4(w_r0 + kb_n + t4 * 16) : make_uint4(0, 0, 0, 0);
                w0b_nxt = ok0 ? ld_cs_u4(w_r0 + kb_n + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                s0_nxt = (t4 == 0 && ok0) ? __ldg(reinterpret_cast<const uint4*>(wsf_r0 + ksf_n)) : make_uint4(0, 0, 0, 0);
                if constexpr (WARP_NT > 1) {
                    w1a_nxt = ok1 ? ld_cs_u4(w_r1 + kb_n + t4 * 16) : make_uint4(0, 0, 0, 0);
                    w1b_nxt = ok1 ? ld_cs_u4(w_r1 + kb_n + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    s1_nxt = (t4 == 0 && ok1) ? __ldg(reinterpret_cast<const uint4*>(wsf_r1 + ksf_n)) : make_uint4(0, 0, 0, 0);
                }
            }
            uint32_t b0_0, b1_0, b0_1, b1_1, c0_0 = 0, c1_0 = 0, c0_1 = 0, c1_1 = 0;
            unpack_b64_quad(w0a_cur, lane, t4, b0_0, b1_0, b0_1, b1_1);
            if constexpr (WARP_NT > 1) unpack_b64_quad(w1a_cur, lane, t4, c0_0, c1_0, c0_1, c1_1);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr0 = mt * 16 + group, mr1 = mr0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr0][sw[0]]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr1][sw[0]]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr0][sw[1]]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr1][sw[1]]);
                uint32_t sfa0 = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][mr0][0])
                              : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][mr1][0]) : 0u);
                mma_nvfp4_m16n8k64(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                   a0, a1, a2, a3, b0_0, b1_0, sfa0, s0_cur.x);
                if constexpr (WARP_NT > 1) {
                    mma_nvfp4_m16n8k64(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                       a0, a1, a2, a3, c0_0, c1_0, sfa0, s1_cur.x);
                }
                uint32_t a4 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr0][sw[2]]);
                uint32_t a5 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr1][sw[2]]);
                uint32_t a6 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr0][sw[3]]);
                uint32_t a7 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr1][sw[3]]);
                uint32_t sfa1 = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][mr0][4])
                              : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][mr1][4]) : 0u);
                mma_nvfp4_m16n8k64(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                   a4, a5, a6, a7, b0_1, b1_1, sfa1, s0_cur.y);
                if constexpr (WARP_NT > 1) {
                    mma_nvfp4_m16n8k64(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                       a4, a5, a6, a7, c0_1, c1_1, sfa1, s1_cur.y);
                }
            }
            unpack_b64_quad(w0b_cur, lane, t4, b0_0, b1_0, b0_1, b1_1);
            if constexpr (WARP_NT > 1) unpack_b64_quad(w1b_cur, lane, t4, c0_0, c1_0, c0_1, c1_1);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr0 = mt * 16 + group, mr1 = mr0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr0][sw[4]]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr1][sw[4]]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr0][sw[5]]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr1][sw[5]]);
                uint32_t sfa2 = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][mr0][8])
                              : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][mr1][8]) : 0u);
                mma_nvfp4_m16n8k64(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                   a0, a1, a2, a3, b0_0, b1_0, sfa2, s0_cur.z);
                if constexpr (WARP_NT > 1) {
                    mma_nvfp4_m16n8k64(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                       a0, a1, a2, a3, c0_0, c1_0, sfa2, s1_cur.z);
                }
                uint32_t a4 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr0][sw[6]]);
                uint32_t a5 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr1][sw[6]]);
                uint32_t a6 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr0][sw[7]]);
                uint32_t a7 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr1][sw[7]]);
                uint32_t sfa3 = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][mr0][12])
                              : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][mr1][12]) : 0u);
                mma_nvfp4_m16n8k64(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                   a4, a5, a6, a7, b0_1, b1_1, sfa3, s0_cur.w);
                if constexpr (WARP_NT > 1) {
                    mma_nvfp4_m16n8k64(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                       a4, a5, a6, a7, c0_1, c1_1, sfa3, s1_cur.w);
                }
            }
            if (step + 1 < n_steps) {
                cp_async_wait<0>();
                __syncthreads();
                w0a_cur = w0a_nxt; w0b_cur = w0b_nxt; s0_cur = s0_nxt;
                if constexpr (WARP_NT > 1) { w1a_cur = w1a_nxt; w1b_cur = w1b_nxt; s1_cur = s1_nxt; }
            }
        }

        float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        auto apply_cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (tanhf(v * inv_cap) * softcap) : v;
        };
        float sx_r0[M_TILES], sx_r1[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group, r1 = r0 + 8;
            sx_r0[mt] = (r0 < M) ? X_rs[r0] : 0.0f;
            sx_r1[mt] = (r1 < M) ? X_rs[r1] : 0.0f;
        }
        #pragma unroll
        for (int ni = 0; ni < WARP_NT; ++ni) {
            int c = row0 + ni * 8 + t4 * 2;
            float sw0_v = (c < N) ? W_rs[c] : 0.0f;
            float sw1_v = (c + 1 < N) ? W_rs[c + 1] : 0.0f;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int r0 = mt * 16 + group, r1 = r0 + 8;
                if (c + 1 < N) {
                    if (r0 < M) {
                        float v0 = apply_cap(acc[mt][ni][0] * sx_r0[mt] * sw0_v);
                        float v1 = apply_cap(acc[mt][ni][1] * sx_r0[mt] * sw1_v);
                        if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r0 * N + c) = make_float2(v0, v1);
                        else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r0 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                    if (r1 < M) {
                        float v0 = apply_cap(acc[mt][ni][2] * sx_r1[mt] * sw0_v);
                        float v1 = apply_cap(acc[mt][ni][3] * sx_r1[mt] * sw1_v);
                        if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r1 * N + c) = make_float2(v0, v1);
                        else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r1 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                } else if (c < N) {
                    if (r0 < M) { float v = apply_cap(acc[mt][ni][0] * sx_r0[mt] * sw0_v); if (out_f32) out_f32[(size_t)r0 * N + c] = v; else out_bf16[(size_t)r0 * N + c] = __float2bfloat16(v); }
                    if (r1 < M) { float v = apply_cap(acc[mt][ni][2] * sx_r1[mt] * sw0_v); if (out_f32) out_f32[(size_t)r1 * N + c] = v; else out_bf16[(size_t)r1 * N + c] = __float2bfloat16(v); }
                }
            }
        }
    }

    // Native SM121a NVFP4xNVFP4 MMA row-invariant linear (fallback for K % 256 != 0).
    template <int M_TILES, int WARP_NT>
    __global__ void nvfp4_linear_reg_v4_kernel(
        const uint8_t* __restrict__ X_q,       // [M, K/2] packed e2m1
        const uint8_t* __restrict__ X_sf,      // [M, K/16] e4m3
        const float* __restrict__ X_rs,        // [M]
        const uint8_t* __restrict__ W_q,       // [N, K/2] packed e2m1
        const uint8_t* __restrict__ W_sf,      // [N, K/16] e4m3
        const float* __restrict__ W_rs,        // [N]
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int M, int N, int K, float softcap
    ) {
        constexpr int BN = 4 * WARP_NT * 8;
        int tid = threadIdx.x;  // 0..127 (4 warps)
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;
        int n0 = blockIdx.x * BN;
        int row0 = n0 + warp * (WARP_NT * 8);
        int k_bytes = K >> 1;
        int k_sf = K >> 4;
        int n_steps = K >> 7;

        __shared__ __align__(128) uint8_t smA[2][M_TILES * 16][64];
        __shared__ __align__(128) uint8_t smSFA[2][M_TILES * 16][8];

        auto load_x = [&](int st, int step) {
            int kb = step << 6;
            int ksf = step << 3;
            constexpr int X_TOT = M_TILES * 16 * 4;
            for (int idx = tid; idx < X_TOT; idx += 128) {
                int r = idx >> 2;
                int c16 = idx & 3;
                int cs = (c16 ^ ((r >> 1) & 3)) << 4;
                cp_async_16_z(&smA[st][r][cs], X_q + (size_t)r * k_bytes + kb + (c16 << 4), r < M);
            }
            cp_async_commit();
            for (int r = tid; r < M_TILES * 16; r += 128) {
                *reinterpret_cast<uint2*>(&smSFA[st][r][0]) = (r < M)
                    ? *reinterpret_cast<const uint2*>(X_sf + (size_t)r * k_sf + ksf)
                    : make_uint2(0, 0);
            }
        };

        if (n_steps > 0) load_x(0, 0);

        float acc[M_TILES][WARP_NT][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            for (int ni = 0; ni < WARP_NT; ++ni)
                for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

        bool ok0 = (row0 + group) < N;
        bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
        const uint8_t* w_r0 = W_q + (size_t)(ok0 ? (row0 + group) : 0) * k_bytes;
        const uint8_t* w_r1 = W_q + (size_t)(ok1 ? (row0 + 8 + group) : 0) * k_bytes;
        const uint8_t* wsf_r0 = W_sf + (size_t)(ok0 ? (row0 + group) : 0) * k_sf;
        const uint8_t* wsf_r1 = W_sf + (size_t)(ok1 ? (row0 + 8 + group) : 0) * k_sf;

        uint4 w0_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
        uint2 sf0_cur = (n_steps > 0 && t4 == 0 && ok0) ? __ldg(reinterpret_cast<const uint2*>(wsf_r0)) : make_uint2(0, 0);
        uint4 w1_cur;
        uint2 sf1_cur = make_uint2(0, 0);
        if constexpr (WARP_NT > 1) {
            w1_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
            sf1_cur = (n_steps > 0 && t4 == 0 && ok1) ? __ldg(reinterpret_cast<const uint2*>(wsf_r1)) : make_uint2(0, 0);
        }
        if (n_steps > 0) {
            cp_async_wait<0>();
            __syncthreads();
        }

        int sw0 = ((0 ^ ((group >> 1) & 3)) << 4) + t4 * 4;
        int sw1 = ((1 ^ ((group >> 1) & 3)) << 4) + t4 * 4;
        int sw2 = ((2 ^ ((group >> 1) & 3)) << 4) + t4 * 4;
        int sw3 = ((3 ^ ((group >> 1) & 3)) << 4) + t4 * 4;

        for (int step = 0; step < n_steps; ++step) {
            int cur = step & 1;
            uint4 w0_nxt, w1_nxt;
            uint2 sf0_nxt = make_uint2(0, 0), sf1_nxt = make_uint2(0, 0);
            if (step + 1 < n_steps) {
                load_x(cur ^ 1, step + 1);
                int kb_n = (step + 1) << 6;
                int ksf_n = (step + 1) << 3;
                w0_nxt = ok0 ? ld_cs_u4(w_r0 + kb_n + t4 * 16) : make_uint4(0, 0, 0, 0);
                sf0_nxt = (t4 == 0 && ok0) ? __ldg(reinterpret_cast<const uint2*>(wsf_r0 + ksf_n)) : make_uint2(0, 0);
                if constexpr (WARP_NT > 1) {
                    w1_nxt = ok1 ? ld_cs_u4(w_r1 + kb_n + t4 * 16) : make_uint4(0, 0, 0, 0);
                    sf1_nxt = (t4 == 0 && ok1) ? __ldg(reinterpret_cast<const uint2*>(wsf_r1 + ksf_n)) : make_uint2(0, 0);
                }
            }
            uint32_t b0_0, b1_0, b0_1, b1_1, c0_0 = 0, c1_0 = 0, c0_1 = 0, c1_1 = 0;
            unpack_b64_quad(w0_cur, lane, t4, b0_0, b1_0, b0_1, b1_1);
            if constexpr (WARP_NT > 1) {
                unpack_b64_quad(w1_cur, lane, t4, c0_0, c1_0, c0_1, c1_1);
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr0 = mt * 16 + group, mr1 = mr0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr0][sw0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr1][sw0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr0][sw1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr1][sw1]);
                uint32_t sfa0 = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][mr0][0])
                              : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][mr1][0]) : 0u);
                mma_nvfp4_m16n8k64(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                   a0, a1, a2, a3, b0_0, b1_0, sfa0, sf0_cur.x);
                if constexpr (WARP_NT > 1) {
                    mma_nvfp4_m16n8k64(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                       a0, a1, a2, a3, c0_0, c1_0, sfa0, sf1_cur.x);
                }
                uint32_t a4 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr0][sw2]);
                uint32_t a5 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr1][sw2]);
                uint32_t a6 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr0][sw3]);
                uint32_t a7 = *reinterpret_cast<const uint32_t*>(&smA[cur][mr1][sw3]);
                uint32_t sfa1 = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][mr0][4])
                              : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(&smSFA[cur][mr1][4]) : 0u);
                mma_nvfp4_m16n8k64(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                   a4, a5, a6, a7, b0_1, b1_1, sfa1, sf0_cur.y);
                if constexpr (WARP_NT > 1) {
                    mma_nvfp4_m16n8k64(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                       a4, a5, a6, a7, c0_1, c1_1, sfa1, sf1_cur.y);
                }
            }
            if (step + 1 < n_steps) {
                cp_async_wait<0>();
                __syncthreads();
                w0_cur = w0_nxt; sf0_cur = sf0_nxt;
                if constexpr (WARP_NT > 1) { w1_cur = w1_nxt; sf1_cur = sf1_nxt; }
            }
        }

        float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        auto apply_cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (tanhf(v * inv_cap) * softcap) : v;
        };
        float sx_r0[M_TILES], sx_r1[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group, r1 = r0 + 8;
            sx_r0[mt] = (r0 < M) ? X_rs[r0] : 0.0f;
            sx_r1[mt] = (r1 < M) ? X_rs[r1] : 0.0f;
        }
        #pragma unroll
        for (int ni = 0; ni < WARP_NT; ++ni) {
            int c = row0 + ni * 8 + t4 * 2;
            float sw0_v = (c < N) ? W_rs[c] : 0.0f;
            float sw1_v = (c + 1 < N) ? W_rs[c + 1] : 0.0f;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int r0 = mt * 16 + group, r1 = r0 + 8;
                if (c + 1 < N) {
                    if (r0 < M) {
                        float v0 = apply_cap(acc[mt][ni][0] * sx_r0[mt] * sw0_v);
                        float v1 = apply_cap(acc[mt][ni][1] * sx_r0[mt] * sw1_v);
                        if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r0 * N + c) = make_float2(v0, v1);
                        else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r0 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                    if (r1 < M) {
                        float v0 = apply_cap(acc[mt][ni][2] * sx_r1[mt] * sw0_v);
                        float v1 = apply_cap(acc[mt][ni][3] * sx_r1[mt] * sw1_v);
                        if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r1 * N + c) = make_float2(v0, v1);
                        else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r1 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                } else if (c < N) {
                    if (r0 < M) { float v = apply_cap(acc[mt][ni][0] * sx_r0[mt] * sw0_v); if (out_f32) out_f32[(size_t)r0 * N + c] = v; else out_bf16[(size_t)r0 * N + c] = __float2bfloat16(v); }
                    if (r1 < M) { float v = apply_cap(acc[mt][ni][2] * sx_r1[mt] * sw0_v); if (out_f32) out_f32[(size_t)r1 * N + c] = v; else out_bf16[(size_t)r1 * N + c] = __float2bfloat16(v); }
                }
            }
        }
    }

    // 1-warp/row fused Inkling-2 MoE router post-op: sigmoid + bias + topk(8) + gather + renorm * scale (E == 128).
    __global__ void inkling2_route_post_topk8_kernel(
        const float* __restrict__ logits,      // [M, 128]
        const float* __restrict__ bias,        // [128]
        int32_t* __restrict__ out_idx,         // [M, 8]
        float* __restrict__ out_w,             // [M, 8]
        float routed_scale
    ) {
        int m = blockIdx.x;
        int lane = threadIdx.x;  // 0..31
        const float* row = logits + (size_t)m * 128;
        float sc[4], sb[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int e = lane + j * 32;
            float s = 1.0f / (1.0f + expf(-row[e]));
            sc[j] = s;
            sb[j] = s + bias[e];
        }
        int pick_e[8];
        float pick_s[8];
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = sb[0];
            int bi = lane;
            #pragma unroll
            for (int j = 1; j < 4; ++j) {
                int e = lane + j * 32;
                if (sb[j] > bv || (sb[j] == bv && e < bi)) {
                    bv = sb[j];
                    bi = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            int win_lane = bi & 31;
            int win_j = bi >> 5;
            float ws = 0.0f;
            if (lane == win_lane) {
                ws = sc[win_j];
                sb[win_j] = -1e38f;
            }
            ws = __shfl_sync(0xFFFFFFFFu, ws, win_lane);
            pick_e[k] = bi;
            pick_s[k] = ws;
            wsum += ws;
        }
        if (lane < 8) {
            out_idx[m * 8 + lane] = pick_e[lane];
            out_w[m * 8 + lane] = (pick_s[lane] / (wsum + 1e-20f)) * routed_scale;
        }
    }

    // Dedicated 1-barrier zero-loop BF16 Tensor Core Linear for K == 64 (96x msg_fg!)
    template <int M_TILES>
    __global__ void bf16_linear_k64_kernel(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int M, int N, float softcap
    ) {
        int tid = threadIdx.x;  // 0..127 (4 warps)
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;
        int n0 = blockIdx.x * 64;
        int row0 = n0 + warp * 16;

        __shared__ __align__(128) __nv_bfloat16 smX[M_TILES * 16][64];
        constexpr int X_TOT = M_TILES * 16 * 8;
        for (int idx = tid; idx < X_TOT; idx += 128) {
            int r = idx >> 3;
            int c = (idx & 7) << 3;
            int cs = c ^ ((r & 7) << 3);
            *reinterpret_cast<uint4*>(&smX[r][cs]) = (r < M)
                ? *reinterpret_cast<const uint4*>(X + (size_t)r * 64 + c)
                : make_uint4(0, 0, 0, 0);
        }
        bool ok0 = (row0 + group) < N;
        bool ok1 = (row0 + 8 + group) < N;
        const __nv_bfloat16* w_r0 = W + (size_t)(ok0 ? (row0 + group) : 0) * 64;
        const __nv_bfloat16* w_r1 = W + (size_t)(ok1 ? (row0 + 8 + group) : 0) * 64;
        uint4 u0_a = ok0 ? ld_cs_u4(w_r0 + t4 * 8) : make_uint4(0, 0, 0, 0);
        uint4 u0_b = ok0 ? ld_cs_u4(w_r0 + 32 + t4 * 8) : make_uint4(0, 0, 0, 0);
        uint4 u1_a = ok1 ? ld_cs_u4(w_r1 + t4 * 8) : make_uint4(0, 0, 0, 0);
        uint4 u1_b = ok1 ? ld_cs_u4(w_r1 + 32 + t4 * 8) : make_uint4(0, 0, 0, 0);
        __syncthreads();

        float acc[M_TILES][2][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            for (int ni = 0; ni < 2; ++ni)
                for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

        uint32_t b0[4], b1[4], c0[4], c1[4];
        unpack_b64_quad(u0_a, lane, t4, b0[0], b0[1], b0[2], b0[3]);
        unpack_b64_quad(u1_a, lane, t4, c0[0], c0[1], c0[2], c0[3]);
        unpack_b64_quad(u0_b, lane, t4, b1[0], b1[1], b1[2], b1[3]);
        unpack_b64_quad(u1_b, lane, t4, c1[0], c1[1], c1[2], c1[3]);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kk0 = ks * 16, kk1 = kk0 + 8;
            int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
            int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
            uint32_t bx = (ks < 2) ? b0[ks * 2] : b1[(ks - 2) * 2];
            uint32_t by = (ks < 2) ? b0[ks * 2 + 1] : b1[(ks - 2) * 2 + 1];
            uint32_t cx = (ks < 2) ? c0[ks * 2] : c1[(ks - 2) * 2];
            uint32_t cy = (ks < 2) ? c0[ks * 2 + 1] : c1[(ks - 2) * 2 + 1];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int r0 = mt * 16 + group, r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smX[r0][o0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smX[r1][o0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smX[r0][o1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smX[r1][o1]);
                mma_bf16_m16n8k16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, bx, by);
                mma_bf16_m16n8k16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, cx, cy);
            }
        }

        float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        auto apply_cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (tanhf(v * inv_cap) * softcap) : v;
        };
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group, r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int c = row0 + ni * 8 + t4 * 2;
                if (r0 < M) {
                    if (c < N) { float v = apply_cap(acc[mt][ni][0]); if (out_f32) out_f32[(size_t)r0 * N + c] = v; else out_bf16[(size_t)r0 * N + c] = __float2bfloat16(v); }
                    if (c + 1 < N) { float v = apply_cap(acc[mt][ni][1]); if (out_f32) out_f32[(size_t)r0 * N + c + 1] = v; else out_bf16[(size_t)r0 * N + c + 1] = __float2bfloat16(v); }
                }
                if (r1 < M) {
                    if (c < N) { float v = apply_cap(acc[mt][ni][2]); if (out_f32) out_f32[(size_t)r1 * N + c] = v; else out_bf16[(size_t)r1 * N + c] = __float2bfloat16(v); }
                    if (c + 1 < N) { float v = apply_cap(acc[mt][ni][3]); if (out_f32) out_f32[(size_t)r1 * N + c + 1] = v; else out_bf16[(size_t)r1 * N + c + 1] = __float2bfloat16(v); }
                }
            }
        }
    }

    // High-occupancy zero-smSFW direct-register NVFP4 FC1 decode (`MAX_C=8/16/32`, optional fused 4/6 NVFP4 quant!)
    template <int MAX_C, bool STREAM_W, bool FUSE_Q = false>
    __global__ void nvfp4_fc1_reg_v3_kernel(
        const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, const float* __restrict__ x_rs,
        const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_tok, const int32_t* __restrict__ ex_ms,
        const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
        const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_sf, const float* __restrict__ w13_outer,
        int w13_outer_stride, __nv_bfloat16* __restrict__ act_out,
        uint8_t* __restrict__ act_q, uint8_t* __restrict__ act_sf, float* __restrict__ act_rs,
        int I, int K, int CAP, float gate_cap, float up_cap
    ) {
        constexpr int MT = (MAX_C + 15) / 16;
        int aidx = blockIdx.y;
        if (aidx >= active_n[0]) return;
        int ex = active_ex[aidx];
        int cnt = ex_cnt[ex];
        int pair_base = blockIdx.x * 32;
        if (pair_base >= I) return;

        int tid = threadIdx.x;  // 0..127 (4 warps)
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
        float outer = w13_outer[ex * w13_outer_stride];

        int row0 = (pair_base + warp * 8) * 2;
        const uint8_t* w_r0 = w13 + w_ex_off + (size_t)(row0 + group) * k_bytes;
        const uint8_t* w_r1 = w13 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes;
        const uint8_t* wsf_r0 = w13_sf + sf_ex_off + (size_t)(row0 + group) * k_sf;
        const uint8_t* wsf_r1 = w13_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf;
        bool ok0 = (row0 + group) < 2 * I;
        bool ok1 = (row0 + 8 + group) < 2 * I;

        auto load_u4 = [](const void* p) -> uint4 {
            return STREAM_W ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
        };
        auto load_u2 = [](const void* p) -> uint2 {
            return __ldg(reinterpret_cast<const uint2*>(p));
        };

        for (int base = 0; base < cnt; base += MAX_C) {
            int n_c = cnt - base;
            if (n_c > MAX_C) n_c = MAX_C;
            if (tid < MAX_C) {
                if (tid < n_c) {
                    int tok = ex_tok[(size_t)ex * CAP + base + tid];
                    sh_tok[tid] = tok;
                    sh_ms[tid] = ex_ms[(size_t)ex * CAP + base + tid];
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

            float d0[MT][4];
            float d1[MT][4];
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

            uint4 u0a_cur = ok0 ? load_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint4 u1a_cur = ok1 ? load_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint2 sf0a_cur = (t4 == 0 && ok0) ? load_u2(wsf_r0) : make_uint2(0, 0);
            uint2 sf1a_cur = (t4 == 0 && ok1) ? load_u2(wsf_r1) : make_uint2(0, 0);
            uint4 u0b_cur = (n_steps >= 2 && ok0) ? load_u4(w_r0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint4 u1b_cur = (n_steps >= 2 && ok1) ? load_u4(w_r1 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint2 sf0b_cur = (n_steps >= 2 && t4 == 0 && ok0) ? load_u2(wsf_r0 + 8) : make_uint2(0, 0);
            uint2 sf1b_cur = (n_steps >= 2 && t4 == 0 && ok1) ? load_u2(wsf_r1 + 8) : make_uint2(0, 0);

            #pragma unroll 1
            for (int step = 0; step + 1 < n_steps; step += 2) {
                int kb_n0 = (step + 2) * 64, ksf_n0 = (step + 2) * 8;
                uint4 u0a_nxt, u1a_nxt, u0b_nxt, u1b_nxt;
                uint2 sf0a_nxt, sf1a_nxt, sf0b_nxt, sf1b_nxt;
                if (step + 2 < n_steps) {
                    u0a_nxt = ok0 ? load_u4(w_r0 + kb_n0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    u1a_nxt = ok1 ? load_u4(w_r1 + kb_n0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    sf0a_nxt = (t4 == 0 && ok0) ? load_u2(wsf_r0 + ksf_n0) : make_uint2(0, 0);
                    sf1a_nxt = (t4 == 0 && ok1) ? load_u2(wsf_r1 + ksf_n0) : make_uint2(0, 0);
                }
                if (step + 3 < n_steps) {
                    u0b_nxt = ok0 ? load_u4(w_r0 + kb_n0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    u1b_nxt = ok1 ? load_u4(w_r1 + kb_n0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    sf0b_nxt = (t4 == 0 && ok0) ? load_u2(wsf_r0 + ksf_n0 + 8) : make_uint2(0, 0);
                    sf1b_nxt = (t4 == 0 && ok1) ? load_u2(wsf_r1 + ksf_n0 + 8) : make_uint2(0, 0);
                }
                run_step(step, u0a_cur, u1a_cur, sf0a_cur, sf1a_cur);
                run_step(step + 1, u0b_cur, u1b_cur, sf0b_cur, sf1b_cur);
                u0a_cur = u0a_nxt; u1a_cur = u1a_nxt; sf0a_cur = sf0a_nxt; sf1a_cur = sf1a_nxt;
                u0b_cur = u0b_nxt; u1b_cur = u1b_nxt; sf0b_cur = sf0b_nxt; sf1b_cur = sf1b_nxt;
            }
            if (n_steps & 1) {
                run_step(n_steps - 1, u0a_cur, u1a_cur, sf0a_cur, sf1a_cur);
            }

            if constexpr (FUSE_Q) {
                __syncthreads();
                float* smAct = reinterpret_cast<float*>(smem);
                int lc0 = warp * 8 + t4, lc1 = lc0 + 4;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int r0 = mt * 16 + group;
                    if (r0 < n_c) {
                        float sc0 = sh_rs[r0];
                        smAct[r0 * 32 + lc0] = softcap_swiglu_f32(d0[mt][0] * sc0, d0[mt][1] * sc0, gate_cap, up_cap);
                        smAct[r0 * 32 + lc1] = softcap_swiglu_f32(d1[mt][0] * sc0, d1[mt][1] * sc0, gate_cap, up_cap);
                    }
                    if constexpr (MAX_C > 8) {
                        int r1 = r0 + 8;
                        if (r1 < n_c) {
                            float sc1 = sh_rs[r1];
                            smAct[r1 * 32 + lc0] = softcap_swiglu_f32(d0[mt][2] * sc1, d0[mt][3] * sc1, gate_cap, up_cap);
                            smAct[r1 * 32 + lc1] = softcap_swiglu_f32(d1[mt][2] * sc1, d1[mt][3] * sc1, gate_cap, up_cap);
                        }
                    }
                }
                __syncthreads();
                int n_blk = n_c * 2;
                if (tid < n_blk) {
                    int r = tid >> 1;
                    int b16 = tid & 1;
                    int ms = sh_ms[r];
                    const float* vp = smAct + r * 32 + b16 * 16;
                    float v[16];
                    float gmax = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        v[j] = vp[j];
                        gmax = fmaxf(gmax, fabsf(v[j]));
                    }
                    float raw_sf6 = gmax * (1.0f / 6.0f);
                    uint8_t sf_b = encode_e4m3_pos(fminf(raw_sf6, 448.0f));
                    float eff6 = decode_e4m3(sf_b);
                    float inv_eff = (eff6 > 0.0f) ? (1.0f / eff6) : 0.0f;
                    uint8_t pk[8];
                    float mae6 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint8_t b = quant_e2m1x2(v[2 * j] * inv_eff, v[2 * j + 1] * inv_eff);
                        pk[j] = b;
                        float2 dec = decode_e2m1x2_f32(b);
                        mae6 += fabsf(v[2 * j] - dec.x * eff6) + fabsf(v[2 * j + 1] - dec.y * eff6);
                    }
                    float raw_sf4 = gmax * 0.25f;
                    if (gmax > 0.0f && raw_sf4 <= 448.0f) {
                        uint8_t sf4_b = encode_e4m3_pos(raw_sf4);
                        float eff4 = decode_e4m3(sf4_b);
                        if (eff4 > 0.0f) {
                            float inv4 = 1.0f / eff4;
                            uint8_t pk4[8];
                            float mae4 = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                uint8_t b = quant_e2m1x2(v[2 * j] * inv4, v[2 * j + 1] * inv4);
                                pk4[j] = b;
                                float2 dec = decode_e2m1x2_f32(b);
                                mae4 += fabsf(v[2 * j] - dec.x * eff4) + fabsf(v[2 * j + 1] - dec.y * eff4);
                            }
                            if (mae4 < mae6) {
                                sf_b = sf4_b;
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) pk[j] = pk4[j];
                            }
                        }
                    }
                    *reinterpret_cast<uint2*>(act_q + (size_t)ms * (I >> 1) + (pair_base >> 1) + b16 * 8) =
                        *reinterpret_cast<const uint2*>(pk);
                    act_sf[(size_t)ms * (I >> 4) + (pair_base >> 4) + b16] = sf_b;
                    if (blockIdx.x == 0 && b16 == 0) act_rs[ms] = 1.0f;
                }
                __syncthreads();
            } else {
                int col0 = pair_base + warp * 8 + t4, col1 = col0 + 4;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int r0 = mt * 16 + group;
                    int ms0 = sh_ms[r0];
                    float sc0 = sh_rs[r0];
                    if (ms0 >= 0) {
                        if (col0 < I) act_out[(size_t)ms0 * I + col0] = __float2bfloat16(softcap_swiglu_f32(d0[mt][0] * sc0, d0[mt][1] * sc0, gate_cap, up_cap));
                        if (col1 < I) act_out[(size_t)ms0 * I + col1] = __float2bfloat16(softcap_swiglu_f32(d1[mt][0] * sc0, d1[mt][1] * sc0, gate_cap, up_cap));
                    }
                    if constexpr (MAX_C > 8) {
                        int r1 = r0 + 8;
                        int ms1 = sh_ms[r1];
                        float sc1 = sh_rs[r1];
                        if (ms1 >= 0) {
                            if (col0 < I) act_out[(size_t)ms1 * I + col0] = __float2bfloat16(softcap_swiglu_f32(d0[mt][2] * sc1, d0[mt][3] * sc1, gate_cap, up_cap));
                            if (col1 < I) act_out[(size_t)ms1 * I + col1] = __float2bfloat16(softcap_swiglu_f32(d1[mt][2] * sc1, d1[mt][3] * sc1, gate_cap, up_cap));
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // High-occupancy zero-smSFW direct-register NVFP4 FC2 decode (`MAX_C=8/16/32`, writes bf16 down_out)
    template <int MAX_C, bool STREAM_W>
    __global__ void nvfp4_fc2_reg_v3_kernel(
        const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_sf, const float* __restrict__ act_rs,
        const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_ms,
        const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
        const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_sf, const float* __restrict__ w2_outer,
        int w2_outer_stride, __nv_bfloat16* __restrict__ down_out,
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
        float outer = w2_outer[ex * w2_outer_stride];

        int row0 = h0 + warp * 16;
        const uint8_t* w_r0 = w2 + w_ex_off + (size_t)(row0 + group) * k_bytes;
        const uint8_t* w_r1 = w2 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes;
        const uint8_t* wsf_r0 = w2_sf + sf_ex_off + (size_t)(row0 + group) * k_sf;
        const uint8_t* wsf_r1 = w2_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf;
        bool ok0 = (row0 + group) < H;
        bool ok1 = (row0 + 8 + group) < H;

        auto load_u4 = [](const void* p) -> uint4 {
            return STREAM_W ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
        };
        auto load_u2 = [](const void* p) -> uint2 {
            return __ldg(reinterpret_cast<const uint2*>(p));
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

            float d0[MT][4];
            float d1[MT][4];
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

            uint4 u0a_cur = ok0 ? load_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint4 u1a_cur = ok1 ? load_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint2 sf0a_cur = (t4 == 0 && ok0) ? load_u2(wsf_r0) : make_uint2(0, 0);
            uint2 sf1a_cur = (t4 == 0 && ok1) ? load_u2(wsf_r1) : make_uint2(0, 0);
            uint4 u0b_cur = (n_steps >= 2 && ok0) ? load_u4(w_r0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint4 u1b_cur = (n_steps >= 2 && ok1) ? load_u4(w_r1 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint2 sf0b_cur = (n_steps >= 2 && t4 == 0 && ok0) ? load_u2(wsf_r0 + 8) : make_uint2(0, 0);
            uint2 sf1b_cur = (n_steps >= 2 && t4 == 0 && ok1) ? load_u2(wsf_r1 + 8) : make_uint2(0, 0);

            #pragma unroll 1
            for (int step = 0; step + 1 < n_steps; step += 2) {
                int kb_n0 = (step + 2) * 64, ksf_n0 = (step + 2) * 8;
                uint4 u0a_nxt, u1a_nxt, u0b_nxt, u1b_nxt;
                uint2 sf0a_nxt, sf1a_nxt, sf0b_nxt, sf1b_nxt;
                if (step + 2 < n_steps) {
                    u0a_nxt = ok0 ? load_u4(w_r0 + kb_n0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    u1a_nxt = ok1 ? load_u4(w_r1 + kb_n0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    sf0a_nxt = (t4 == 0 && ok0) ? load_u2(wsf_r0 + ksf_n0) : make_uint2(0, 0);
                    sf1a_nxt = (t4 == 0 && ok1) ? load_u2(wsf_r1 + ksf_n0) : make_uint2(0, 0);
                }
                if (step + 3 < n_steps) {
                    u0b_nxt = ok0 ? load_u4(w_r0 + kb_n0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    u1b_nxt = ok1 ? load_u4(w_r1 + kb_n0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    sf0b_nxt = (t4 == 0 && ok0) ? load_u2(wsf_r0 + ksf_n0 + 8) : make_uint2(0, 0);
                    sf1b_nxt = (t4 == 0 && ok1) ? load_u2(wsf_r1 + ksf_n0 + 8) : make_uint2(0, 0);
                }
                run_step(step, u0a_cur, u1a_cur, sf0a_cur, sf1a_cur);
                run_step(step + 1, u0b_cur, u1b_cur, sf0b_cur, sf1b_cur);
                u0a_cur = u0a_nxt; u1a_cur = u1a_nxt; sf0a_cur = sf0a_nxt; sf1a_cur = sf1a_nxt;
                u0b_cur = u0b_nxt; u1b_cur = u1b_nxt; sf0b_cur = sf0b_nxt; sf1b_cur = sf1b_nxt;
            }
            if (n_steps & 1) {
                run_step(n_steps - 1, u0a_cur, u1a_cur, sf0a_cur, sf1a_cur);
            }

            int col0 = row0 + t4 * 2, col1 = row0 + 8 + t4 * 2;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r0 = mt * 16 + group;
                int ms0 = sh_ms[r0];
                float sc0 = sh_rs[r0];
                if (ms0 >= 0) {
                    if (col0 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms0 * H + col0) = __float22bfloat162_rn(make_float2(d0[mt][0] * sc0, d0[mt][1] * sc0));
                    if (col1 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms0 * H + col1) = __float22bfloat162_rn(make_float2(d1[mt][0] * sc0, d1[mt][1] * sc0));
                }
                if constexpr (MAX_C > 8) {
                    int r1 = r0 + 8;
                    int ms1 = sh_ms[r1];
                    float sc1 = sh_rs[r1];
                    if (ms1 >= 0) {
                        if (col0 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms1 * H + col0) = __float22bfloat162_rn(make_float2(d0[mt][2] * sc1, d0[mt][3] * sc1));
                        if (col1 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms1 * H + col1) = __float22bfloat162_rn(make_float2(d1[mt][2] * sc1, d1[mt][3] * sc1));
                    }
                }
            }
            __syncthreads();
        }
    }

    // Single-weight-read NVFP4 FC1 decode for M=17..64 (`MT=2 -> MAX_C=32`, `MT=4 -> MAX_C=64`; BK=512 smA!)
    // Eliminates ALL 2x-4x hot-expert weight re-reads while keeping SMEM <= 18.4 KB (4 CTAs/SM)!
    template <int MT, bool STREAM_W>
    __global__ void nvfp4_fc1_reg_v4_kernel(
        const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, const float* __restrict__ x_rs,
        const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_tok, const int32_t* __restrict__ ex_ms,
        const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
        const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_sf, const float* __restrict__ w13_outer,
        int w13_outer_stride, __nv_bfloat16* __restrict__ act_out,
        int I, int K, int CAP, float gate_cap, float up_cap
    ) {
        constexpr int MAX_C = MT * 16;
        int aidx = blockIdx.y;
        if (aidx >= active_n[0]) return;
        int ex = active_ex[aidx];
        int cnt = ex_cnt[ex];
        int pair_base = blockIdx.x * 32;
        if (pair_base >= I) return;

        int tid = threadIdx.x;  // 0..127 (4 warps)
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;
        int k_bytes = K >> 1, k_sf = K >> 4, n_steps = K >> 7;

        // BK = 512 => 256 B x_q + 32 B x_sf per row (4 steps of k=128 per tile!)
        __shared__ __align__(128) uint8_t smA[MAX_C][256];
        __shared__ __align__(128) uint8_t smSFA[MAX_C][32];
        __shared__ int32_t sh_tok[MAX_C];
        __shared__ int32_t sh_ms[MAX_C];
        __shared__ float sh_rs[MAX_C];

        size_t w_ex_off = (size_t)ex * (2 * I) * k_bytes;
        size_t sf_ex_off = (size_t)ex * (2 * I) * k_sf;
        float outer = w13_outer[ex * w13_outer_stride];

        int row0 = (pair_base + warp * 8) * 2;
        const uint8_t* w_r0 = w13 + w_ex_off + (size_t)(row0 + group) * k_bytes;
        const uint8_t* w_r1 = w13 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes;
        const uint8_t* wsf_r0 = w13_sf + sf_ex_off + (size_t)(row0 + group) * k_sf;
        const uint8_t* wsf_r1 = w13_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf;
        bool ok0 = (row0 + group) < 2 * I;
        bool ok1 = (row0 + 8 + group) < 2 * I;

        auto load_u4 = [](const void* p) -> uint4 {
            return STREAM_W ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
        };
        auto load_u2 = [](const void* p) -> uint2 {
            return __ldg(reinterpret_cast<const uint2*>(p));
        };

        for (int base = 0; base < cnt; base += MAX_C) {
            int n_c = cnt - base;
            if (n_c > MAX_C) n_c = MAX_C;
            if (tid < MAX_C) {
                if (tid < n_c) {
                    int tok = ex_tok[(size_t)ex * CAP + base + tid];
                    sh_tok[tid] = tok;
                    sh_ms[tid] = ex_ms[(size_t)ex * CAP + base + tid];
                    sh_rs[tid] = x_rs[tok] * outer;
                } else {
                    sh_tok[tid] = -1; sh_ms[tid] = -1; sh_rs[tid] = 0.0f;
                }
            }
            __syncthreads();

            float d0[MT][4], d1[MT][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                for (int t = 0; t < 4; ++t) { d0[mt][t] = 0.f; d1[mt][t] = 0.f; }

            auto stage_a_tile = [&](int kb0, int ksf0) {
                int rem_kb = k_bytes - kb0;
                int t_u4 = (rem_kb >= 256) ? 16 : (rem_kb >> 4);
                int tot_a = n_c * t_u4;
                for (int idx = tid; idx < tot_a; idx += 128) {
                    int r = idx / t_u4, c4 = idx - r * t_u4;
                    int tok = sh_tok[r];
                    *reinterpret_cast<uint4*>(&smA[r][c4 << 4]) =
                        *reinterpret_cast<const uint4*>(x_q + (size_t)tok * k_bytes + kb0 + (c4 << 4));
                }
                int rem_sf = k_sf - ksf0;
                int t_sf = (rem_sf >= 32) ? 8 : (rem_sf >> 2);
                int tot_sf = n_c * t_sf;
                for (int idx = tid; idx < tot_sf; idx += 128) {
                    int r = idx / t_sf, c4 = idx - r * t_sf;
                    int tok = sh_tok[r];
                    *reinterpret_cast<uint32_t*>(&smSFA[r][c4 << 2]) =
                        *reinterpret_cast<const uint32_t*>(x_sf + (size_t)tok * k_sf + ksf0 + (c4 << 2));
                }
            };

            auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
                uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
                unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
                unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
                int s_loc = st & 3;
                int kb_loc = s_loc * 64, ksf_loc = s_loc * 8;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt * 16 < n_c) {
                        int r0 = mt * 16 + group, r1 = r0 + 8;
                        bool v0 = (r0 < n_c), v1 = (r1 < n_c);
                        const uint8_t* a_r0 = &smA[r0][kb_loc];
                        const uint8_t* a_r1 = &smA[r1][kb_loc];
                        {
                            uint32_t a0 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + t4 * 4) : 0u;
                            uint32_t a1 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + t4 * 4) : 0u;
                            uint32_t a2 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + 16 + t4 * 4) : 0u;
                            uint32_t a3 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + 16 + t4 * 4) : 0u;
                            uint32_t sfa = (t4 == 0 && v0) ? *reinterpret_cast<const uint32_t*>(&smSFA[r0][ksf_loc])
                                         : ((t4 == 1 && v1) ? *reinterpret_cast<const uint32_t*>(&smSFA[r1][ksf_loc]) : 0u);
                            mma_nvfp4_m16n8k64(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sf0.x);
                            mma_nvfp4_m16n8k64(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_0, c1_0, sfa, sf1.x);
                        }
                        {
                            uint32_t a0 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + 32 + t4 * 4) : 0u;
                            uint32_t a1 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + 32 + t4 * 4) : 0u;
                            uint32_t a2 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + 48 + t4 * 4) : 0u;
                            uint32_t a3 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + 48 + t4 * 4) : 0u;
                            uint32_t sfa = (t4 == 0 && v0) ? *reinterpret_cast<const uint32_t*>(&smSFA[r0][ksf_loc + 4])
                                         : ((t4 == 1 && v1) ? *reinterpret_cast<const uint32_t*>(&smSFA[r1][ksf_loc + 4]) : 0u);
                            mma_nvfp4_m16n8k64(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sf0.y);
                            mma_nvfp4_m16n8k64(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_1, c1_1, sfa, sf1.y);
                        }
                    }
                }
            };

            // Overlap 1-step weight prefetch with first smA load (saves 24 regs -> 4-5 CTAs/SM!)
            uint4 u0_cur = ok0 ? load_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint4 u1_cur = ok1 ? load_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint2 sf0_cur = (t4 == 0 && ok0) ? load_u2(wsf_r0) : make_uint2(0, 0);
            uint2 sf1_cur = (t4 == 0 && ok1) ? load_u2(wsf_r1) : make_uint2(0, 0);
            stage_a_tile(0, 0);
            __syncthreads();

            #pragma unroll 1
            for (int step = 0; step < n_steps; ++step) {
                int kb_n = (step + 1) * 64, ksf_n = (step + 1) * 8;
                uint4 u0_nxt, u1_nxt;
                uint2 sf0_nxt, sf1_nxt;
                if (step + 1 < n_steps) {
                    u0_nxt = ok0 ? load_u4(w_r0 + kb_n + t4 * 16) : make_uint4(0, 0, 0, 0);
                    u1_nxt = ok1 ? load_u4(w_r1 + kb_n + t4 * 16) : make_uint4(0, 0, 0, 0);
                    sf0_nxt = (t4 == 0 && ok0) ? load_u2(wsf_r0 + ksf_n) : make_uint2(0, 0);
                    sf1_nxt = (t4 == 0 && ok1) ? load_u2(wsf_r1 + ksf_n) : make_uint2(0, 0);
                }
                run_step(step, u0_cur, u1_cur, sf0_cur, sf1_cur);
                u0_cur = u0_nxt; u1_cur = u1_nxt; sf0_cur = sf0_nxt; sf1_cur = sf1_nxt;
                if ((step & 3) == 3 && (step + 1) < n_steps) {
                    __syncthreads();
                    stage_a_tile(kb_n, ksf_n);
                    __syncthreads();
                }
            }

            int col0 = pair_base + warp * 8 + t4, col1 = col0 + 4;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt * 16 < n_c) {
                    int r0 = mt * 16 + group, r1 = r0 + 8;
                    int ms0 = sh_ms[r0]; float sc0 = sh_rs[r0];
                    if (ms0 >= 0) {
                        if (col0 < I) act_out[(size_t)ms0 * I + col0] = __float2bfloat16(softcap_swiglu_f32(d0[mt][0] * sc0, d0[mt][1] * sc0, gate_cap, up_cap));
                        if (col1 < I) act_out[(size_t)ms0 * I + col1] = __float2bfloat16(softcap_swiglu_f32(d1[mt][0] * sc0, d1[mt][1] * sc0, gate_cap, up_cap));
                    }
                    int ms1 = sh_ms[r1]; float sc1 = sh_rs[r1];
                    if (ms1 >= 0) {
                        if (col0 < I) act_out[(size_t)ms1 * I + col0] = __float2bfloat16(softcap_swiglu_f32(d0[mt][2] * sc1, d0[mt][3] * sc1, gate_cap, up_cap));
                        if (col1 < I) act_out[(size_t)ms1 * I + col1] = __float2bfloat16(softcap_swiglu_f32(d1[mt][2] * sc1, d1[mt][3] * sc1, gate_cap, up_cap));
                    }
                }
            }
            if (base + MAX_C < cnt) __syncthreads();
        }
    }

    // Single-weight-read NVFP4 FC2 decode for M=17..64 (BK=512 smA, bf16 down_out, ZERO weight re-reads!)
    template <int MT, bool STREAM_W>
    __global__ void nvfp4_fc2_reg_v4_kernel(
        const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_sf, const float* __restrict__ act_rs,
        const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_ms,
        const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
        const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_sf, const float* __restrict__ w2_outer,
        int w2_outer_stride, __nv_bfloat16* __restrict__ down_out,
        int H, int I, int CAP
    ) {
        constexpr int MAX_C = MT * 16;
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
        int k_bytes = I >> 1, k_sf = I >> 4, n_steps = I >> 7;

        __shared__ __align__(128) uint8_t smA[MAX_C][256];
        __shared__ __align__(128) uint8_t smSFA[MAX_C][32];
        __shared__ int32_t sh_ms[MAX_C];
        __shared__ float sh_rs[MAX_C];

        size_t w_ex_off = (size_t)ex * H * k_bytes;
        size_t sf_ex_off = (size_t)ex * H * k_sf;
        float outer = w2_outer[ex * w2_outer_stride];

        int row0 = h0 + warp * 16;
        const uint8_t* w_r0 = w2 + w_ex_off + (size_t)(row0 + group) * k_bytes;
        const uint8_t* w_r1 = w2 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes;
        const uint8_t* wsf_r0 = w2_sf + sf_ex_off + (size_t)(row0 + group) * k_sf;
        const uint8_t* wsf_r1 = w2_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf;
        bool ok0 = (row0 + group) < H;
        bool ok1 = (row0 + 8 + group) < H;

        auto load_u4 = [](const void* p) -> uint4 {
            return STREAM_W ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
        };
        auto load_u2 = [](const void* p) -> uint2 {
            return __ldg(reinterpret_cast<const uint2*>(p));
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

            float d0[MT][4], d1[MT][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                for (int t = 0; t < 4; ++t) { d0[mt][t] = 0.f; d1[mt][t] = 0.f; }

            auto stage_a_tile = [&](int kb0, int ksf0) {
                int rem_kb = k_bytes - kb0;
                int t_u4 = (rem_kb >= 256) ? 16 : (rem_kb >> 4);
                int tot_a = n_c * t_u4;
                for (int idx = tid; idx < tot_a; idx += 128) {
                    int r = idx / t_u4, c4 = idx - r * t_u4;
                    int ms = sh_ms[r];
                    *reinterpret_cast<uint4*>(&smA[r][c4 << 4]) =
                        *reinterpret_cast<const uint4*>(act_q + (size_t)ms * k_bytes + kb0 + (c4 << 4));
                }
                int rem_sf = k_sf - ksf0;
                int t_sf = (rem_sf >= 32) ? 8 : (rem_sf >> 2);
                int tot_sf = n_c * t_sf;
                for (int idx = tid; idx < tot_sf; idx += 128) {
                    int r = idx / t_sf, c4 = idx - r * t_sf;
                    int ms = sh_ms[r];
                    *reinterpret_cast<uint32_t*>(&smSFA[r][c4 << 2]) =
                        *reinterpret_cast<const uint32_t*>(act_sf + (size_t)ms * k_sf + ksf0 + (c4 << 2));
                }
            };

            auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
                uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
                unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
                unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
                int s_loc = st & 3;
                int kb_loc = s_loc * 64, ksf_loc = s_loc * 8;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt * 16 < n_c) {
                        int r0 = mt * 16 + group, r1 = r0 + 8;
                        bool v0 = (r0 < n_c), v1 = (r1 < n_c);
                        const uint8_t* a_r0 = &smA[r0][kb_loc];
                        const uint8_t* a_r1 = &smA[r1][kb_loc];
                        {
                            uint32_t a0 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + t4 * 4) : 0u;
                            uint32_t a1 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + t4 * 4) : 0u;
                            uint32_t a2 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + 16 + t4 * 4) : 0u;
                            uint32_t a3 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + 16 + t4 * 4) : 0u;
                            uint32_t sfa = (t4 == 0 && v0) ? *reinterpret_cast<const uint32_t*>(&smSFA[r0][ksf_loc])
                                         : ((t4 == 1 && v1) ? *reinterpret_cast<const uint32_t*>(&smSFA[r1][ksf_loc]) : 0u);
                            mma_nvfp4_m16n8k64(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sf0.x);
                            mma_nvfp4_m16n8k64(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_0, c1_0, sfa, sf1.x);
                        }
                        {
                            uint32_t a0 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + 32 + t4 * 4) : 0u;
                            uint32_t a1 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + 32 + t4 * 4) : 0u;
                            uint32_t a2 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + 48 + t4 * 4) : 0u;
                            uint32_t a3 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + 48 + t4 * 4) : 0u;
                            uint32_t sfa = (t4 == 0 && v0) ? *reinterpret_cast<const uint32_t*>(&smSFA[r0][ksf_loc + 4])
                                         : ((t4 == 1 && v1) ? *reinterpret_cast<const uint32_t*>(&smSFA[r1][ksf_loc + 4]) : 0u);
                            mma_nvfp4_m16n8k64(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sf0.y);
                            mma_nvfp4_m16n8k64(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_1, c1_1, sfa, sf1.y);
                        }
                    }
                }
            };

            uint4 u0_cur = ok0 ? load_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint4 u1_cur = ok1 ? load_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint2 sf0_cur = (t4 == 0 && ok0) ? load_u2(wsf_r0) : make_uint2(0, 0);
            uint2 sf1_cur = (t4 == 0 && ok1) ? load_u2(wsf_r1) : make_uint2(0, 0);
            stage_a_tile(0, 0);
            __syncthreads();

            #pragma unroll 1
            for (int step = 0; step < n_steps; ++step) {
                int kb_n = (step + 1) * 64, ksf_n = (step + 1) * 8;
                uint4 u0_nxt, u1_nxt;
                uint2 sf0_nxt, sf1_nxt;
                if (step + 1 < n_steps) {
                    u0_nxt = ok0 ? load_u4(w_r0 + kb_n + t4 * 16) : make_uint4(0, 0, 0, 0);
                    u1_nxt = ok1 ? load_u4(w_r1 + kb_n + t4 * 16) : make_uint4(0, 0, 0, 0);
                    sf0_nxt = (t4 == 0 && ok0) ? load_u2(wsf_r0 + ksf_n) : make_uint2(0, 0);
                    sf1_nxt = (t4 == 0 && ok1) ? load_u2(wsf_r1 + ksf_n) : make_uint2(0, 0);
                }
                run_step(step, u0_cur, u1_cur, sf0_cur, sf1_cur);
                u0_cur = u0_nxt; u1_cur = u1_nxt; sf0_cur = sf0_nxt; sf1_cur = sf1_nxt;
                if ((step & 3) == 3 && (step + 1) < n_steps) {
                    __syncthreads();
                    stage_a_tile(kb_n, ksf_n);
                    __syncthreads();
                }
            }

            int col0 = row0 + t4 * 2, col1 = row0 + 8 + t4 * 2;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt * 16 < n_c) {
                    int r0 = mt * 16 + group, r1 = r0 + 8;
                    int ms0 = sh_ms[r0]; float sc0 = sh_rs[r0];
                    if (ms0 >= 0) {
                        if (col0 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms0 * H + col0) = __float22bfloat162_rn(make_float2(d0[mt][0] * sc0, d0[mt][1] * sc0));
                        if (col1 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms0 * H + col1) = __float22bfloat162_rn(make_float2(d1[mt][0] * sc0, d1[mt][1] * sc0));
                    }
                    int ms1 = sh_ms[r1]; float sc1 = sh_rs[r1];
                    if (ms1 >= 0) {
                        if (col0 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms1 * H + col0) = __float22bfloat162_rn(make_float2(d0[mt][2] * sc1, d0[mt][3] * sc1));
                        if (col1 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms1 * H + col1) = __float22bfloat162_rn(make_float2(d1[mt][2] * sc1, d1[mt][3] * sc1));
                    }
                }
            }
            if (base + MAX_C < cnt) __syncthreads();
        }
    }

    // Coalesced uint4 (8 bf16) weighted MoE reduce for decode (`M <= 64`, 2x less DRAM than fp32 down_buf!)
    __global__ void moe_weighted_reduce_bf16_kernel(
        const __nv_bfloat16* __restrict__ down_bf16,  // [M * K_top, H]
        const int32_t* __restrict__ topk_idx,         // [M, K_top]
        const float* __restrict__ topk_w,             // [M, K_top]
        __nv_bfloat16* __restrict__ out,              // [M, H]
        int H, int E, int K_top
    ) {
        int m = blockIdx.x;
        int tid = threadIdx.x;
        __shared__ float sh_w[16];
        __shared__ uint8_t sh_ok[16];
        if (tid < K_top) {
            int ex = topk_idx[m * K_top + tid];
            sh_ok[tid] = (ex >= 0 && ex < E) ? 1 : 0;
            sh_w[tid] = topk_w[m * K_top + tid];
        }
        __syncthreads();

        int n_vec = H >> 3;
        int ms_base = m * K_top;
        for (int v = tid; v < n_vec; v += blockDim.x) {
            int h = v << 3;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
            #pragma unroll 8
            for (int k = 0; k < K_top; ++k) {
                if (sh_ok[k]) {
                    float w = sh_w[k];
                    uint4 u = *reinterpret_cast<const uint4*>(down_bf16 + (size_t)(ms_base + k) * H + h);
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
            __nv_bfloat162 ob[4] = {
                __float22bfloat162_rn(make_float2(s0, s1)),
                __float22bfloat162_rn(make_float2(s2, s3)),
                __float22bfloat162_rn(make_float2(s4, s5)),
                __float22bfloat162_rn(make_float2(s6, s7)),
            };
            *reinterpret_cast<uint4*>(out + (size_t)m * H + h) = *reinterpret_cast<const uint4*>(ob);
        }
    }

    // High-occupancy direct-register zero-K-barrier MXFP8 FC1 decode (INTERLEAVED=true, active_ex, ld_cs_u4)
    template <int MAX_C, bool STREAM_W>
    __global__ void mxfp8_fc1_reg_v2_kernel(
        const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf,
        const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_tok, const int32_t* __restrict__ ex_ms,
        const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
        const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_sf,
        int s_rows_per_ex, int s_row_div, __nv_bfloat16* __restrict__ act_out,
        int I, int K, int CAP, float gate_cap, float up_cap
    ) {
        int aidx = blockIdx.y;
        if (aidx >= active_n[0]) return;
        int ex = active_ex[aidx];
        int cnt = ex_cnt[ex];
        int pair_base = blockIdx.x * 32;
        if (pair_base >= I) return;

        int tid = threadIdx.x;  // 0..127 (4 warps)
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;
        int k_sf = K >> 5, n_steps = K >> 6;  // 64 FP8 weights per step = 2 x k32

        extern __shared__ uint8_t smem[];
        uint8_t* smA = smem;
        uint8_t* smSFA = smA + MAX_C * K;
        __shared__ int32_t sh_tok[MAX_C];
        __shared__ int32_t sh_ms[MAX_C];

        size_t w_ex_off = (size_t)ex * (2 * I) * K;
        size_t sf_ex_off = (size_t)ex * s_rows_per_ex * k_sf;

        int row0 = (pair_base + warp * 8) * 2;
        bool ok0 = (row0 + group) < 2 * I;
        bool ok1 = (row0 + 8 + group) < 2 * I;
        const uint8_t* w_r0 = w13 + w_ex_off + (size_t)(ok0 ? (row0 + group) : 0) * K;
        const uint8_t* w_r1 = w13 + w_ex_off + (size_t)(ok1 ? (row0 + 8 + group) : 0) * K;
        const uint8_t* wsf_r0 = w13_sf + sf_ex_off + (size_t)(ok0 ? ((row0 + group) / s_row_div) : 0) * k_sf;
        const uint8_t* wsf_r1 = w13_sf + sf_ex_off + (size_t)(ok1 ? ((row0 + 8 + group) / s_row_div) : 0) * k_sf;

        auto load_u4 = [](const void* p) -> uint4 {
            return STREAM_W ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
        };
        auto load_u16 = [](const void* p) -> uint16_t {
            return __ldg(reinterpret_cast<const uint16_t*>(p));
        };

        for (int base = 0; base < cnt; base += MAX_C) {
            int n_c = cnt - base;
            if (n_c > MAX_C) n_c = MAX_C;
            if (tid < MAX_C) {
                if (tid < n_c) {
                    sh_tok[tid] = ex_tok[(size_t)ex * CAP + base + tid];
                    sh_ms[tid] = ex_ms[(size_t)ex * CAP + base + tid];
                } else {
                    sh_tok[tid] = -1; sh_ms[tid] = -1;
                }
            }
            __syncthreads();

            int a_u4_row = K >> 4;
            int total_a_u4 = n_c * a_u4_row;
            for (int idx = tid; idx < total_a_u4; idx += 128) {
                int r = idx / a_u4_row, c4 = idx - r * a_u4_row;
                int tok = sh_tok[r];
                *reinterpret_cast<uint4*>(smA + r * K + (c4 << 4)) =
                    *reinterpret_cast<const uint4*>(x_q + (size_t)tok * K + (c4 << 4));
            }
            int total_sf = n_c * (k_sf >> 1);
            for (int idx = tid; idx < total_sf; idx += 128) {
                int r = idx / (k_sf >> 1), c2 = idx - r * (k_sf >> 1);
                int tok = sh_tok[r];
                *reinterpret_cast<uint16_t*>(smSFA + r * k_sf + (c2 << 1)) =
                    *reinterpret_cast<const uint16_t*>(x_sf + (size_t)tok * k_sf + (c2 << 1));
            }
            __syncthreads();

            float d0[4] = {0.f, 0.f, 0.f, 0.f};
            float d1[4] = {0.f, 0.f, 0.f, 0.f};

            auto run_step = [&](int st, uint4 u0, uint4 u1, uint16_t sf0, uint16_t sf1) {
                uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
                unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
                unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);

                int kb = st * 64, ksf = st * 2;
                const uint8_t* a_r0 = smA + group * K + kb;
                const uint8_t* a_r1 = (MAX_C > 8) ? (smA + (group + 8) * K + kb) : a_r0;
                {
                    uint32_t a0 = (group < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + t4 * 4) : 0u;
                    uint32_t a1 = (MAX_C > 8 && group + 8 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + t4 * 4) : 0u;
                    uint32_t a2 = (group < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 16 + t4 * 4) : 0u;
                    uint32_t a3 = (MAX_C > 8 && group + 8 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 16 + t4 * 4) : 0u;
                    uint32_t sfa = (t4 == 0 && group < n_c) ? (uint32_t)smSFA[group * k_sf + ksf]
                                 : ((MAX_C > 8 && t4 == 1 && group + 8 < n_c) ? (uint32_t)smSFA[(group + 8) * k_sf + ksf] : 0u);
                    mma_mxfp8_m16n8k32(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_0, b1_0, sfa, (uint32_t)(sf0 & 0xFFu));
                    mma_mxfp8_m16n8k32(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, c0_0, c1_0, sfa, (uint32_t)(sf1 & 0xFFu));
                }
                {
                    uint32_t a0 = (group < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 32 + t4 * 4) : 0u;
                    uint32_t a1 = (MAX_C > 8 && group + 8 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 32 + t4 * 4) : 0u;
                    uint32_t a2 = (group < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 48 + t4 * 4) : 0u;
                    uint32_t a3 = (MAX_C > 8 && group + 8 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 48 + t4 * 4) : 0u;
                    uint32_t sfa = (t4 == 0 && group < n_c) ? (uint32_t)smSFA[group * k_sf + ksf + 1]
                                 : ((MAX_C > 8 && t4 == 1 && group + 8 < n_c) ? (uint32_t)smSFA[(group + 8) * k_sf + ksf + 1] : 0u);
                    mma_mxfp8_m16n8k32(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_1, b1_1, sfa, (uint32_t)(sf0 >> 8));
                    mma_mxfp8_m16n8k32(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, c0_1, c1_1, sfa, (uint32_t)(sf1 >> 8));
                }
            };

            uint4 u0a_cur = ok0 ? load_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint4 u1a_cur = ok1 ? load_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint16_t sf0a_cur = (t4 == 0 && ok0) ? load_u16(wsf_r0) : 0u;
            uint16_t sf1a_cur = (t4 == 0 && ok1) ? load_u16(wsf_r1) : 0u;
            uint4 u0b_cur = (n_steps >= 2 && ok0) ? load_u4(w_r0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint4 u1b_cur = (n_steps >= 2 && ok1) ? load_u4(w_r1 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint16_t sf0b_cur = (n_steps >= 2 && t4 == 0 && ok0) ? load_u16(wsf_r0 + 2) : 0u;
            uint16_t sf1b_cur = (n_steps >= 2 && t4 == 0 && ok1) ? load_u16(wsf_r1 + 2) : 0u;

            #pragma unroll 1
            for (int step = 0; step + 1 < n_steps; step += 2) {
                int kb_n0 = (step + 2) * 64, ksf_n0 = (step + 2) * 2;
                uint4 u0a_nxt, u1a_nxt, u0b_nxt, u1b_nxt;
                uint16_t sf0a_nxt = 0u, sf1a_nxt = 0u, sf0b_nxt = 0u, sf1b_nxt = 0u;
                if (step + 2 < n_steps) {
                    u0a_nxt = ok0 ? load_u4(w_r0 + kb_n0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    u1a_nxt = ok1 ? load_u4(w_r1 + kb_n0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    sf0a_nxt = (t4 == 0 && ok0) ? load_u16(wsf_r0 + ksf_n0) : 0u;
                    sf1a_nxt = (t4 == 0 && ok1) ? load_u16(wsf_r1 + ksf_n0) : 0u;
                }
                if (step + 3 < n_steps) {
                    u0b_nxt = ok0 ? load_u4(w_r0 + kb_n0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    u1b_nxt = ok1 ? load_u4(w_r1 + kb_n0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    sf0b_nxt = (t4 == 0 && ok0) ? load_u16(wsf_r0 + ksf_n0 + 2) : 0u;
                    sf1b_nxt = (t4 == 0 && ok1) ? load_u16(wsf_r1 + ksf_n0 + 2) : 0u;
                }
                run_step(step, u0a_cur, u1a_cur, sf0a_cur, sf1a_cur);
                run_step(step + 1, u0b_cur, u1b_cur, sf0b_cur, sf1b_cur);
                u0a_cur = u0a_nxt; u1a_cur = u1a_nxt; sf0a_cur = sf0a_nxt; sf1a_cur = sf1a_nxt;
                u0b_cur = u0b_nxt; u1b_cur = u1b_nxt; sf0b_cur = sf0b_nxt; sf1b_cur = sf1b_nxt;
            }
            if (n_steps & 1) {
                run_step(n_steps - 1, u0a_cur, u1a_cur, sf0a_cur, sf1a_cur);
            }

            int ms0 = sh_ms[group];
            int col0 = pair_base + warp * 8 + t4, col1 = col0 + 4;
            if (ms0 >= 0) {
                if (col0 < I) act_out[(size_t)ms0 * I + col0] = __float2bfloat16(softcap_swiglu_f32(d0[0], d0[1], gate_cap, up_cap));
                if (col1 < I) act_out[(size_t)ms0 * I + col1] = __float2bfloat16(softcap_swiglu_f32(d1[0], d1[1], gate_cap, up_cap));
            }
            if constexpr (MAX_C > 8) {
                int ms1 = sh_ms[group + 8];
                if (ms1 >= 0) {
                    if (col0 < I) act_out[(size_t)ms1 * I + col0] = __float2bfloat16(softcap_swiglu_f32(d0[2], d0[3], gate_cap, up_cap));
                    if (col1 < I) act_out[(size_t)ms1 * I + col1] = __float2bfloat16(softcap_swiglu_f32(d1[2], d1[3], gate_cap, up_cap));
                }
            }
            __syncthreads();
        }
    }

    // High-occupancy direct-register zero-K-barrier MXFP8 FC2 decode (writes bf16 down_out)
    template <int MAX_C, bool STREAM_W>
    __global__ void mxfp8_fc2_reg_v2_kernel(
        const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_sf,
        const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_ms,
        const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
        const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_sf,
        int s_rows_per_ex, int s_row_div, __nv_bfloat16* __restrict__ down_out,
        int H, int I, int CAP
    ) {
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
        int k_sf = I >> 5, n_steps = I >> 6;

        extern __shared__ uint8_t smem[];
        uint8_t* smA = smem;
        uint8_t* smSFA = smA + MAX_C * I;
        __shared__ int32_t sh_ms[MAX_C];

        size_t w_ex_off = (size_t)ex * H * I;
        size_t sf_ex_off = (size_t)ex * s_rows_per_ex * k_sf;

        int row0 = h0 + warp * 16;
        bool ok0 = (row0 + group) < H;
        bool ok1 = (row0 + 8 + group) < H;
        const uint8_t* w_r0 = w2 + w_ex_off + (size_t)(ok0 ? (row0 + group) : 0) * I;
        const uint8_t* w_r1 = w2 + w_ex_off + (size_t)(ok1 ? (row0 + 8 + group) : 0) * I;
        const uint8_t* wsf_r0 = w2_sf + sf_ex_off + (size_t)(ok0 ? ((row0 + group) / s_row_div) : 0) * k_sf;
        const uint8_t* wsf_r1 = w2_sf + sf_ex_off + (size_t)(ok1 ? ((row0 + 8 + group) / s_row_div) : 0) * k_sf;

        auto load_u4 = [](const void* p) -> uint4 {
            return STREAM_W ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
        };
        auto load_u16 = [](const void* p) -> uint16_t {
            return __ldg(reinterpret_cast<const uint16_t*>(p));
        };

        for (int base = 0; base < cnt; base += MAX_C) {
            int n_c = cnt - base;
            if (n_c > MAX_C) n_c = MAX_C;
            if (tid < MAX_C) {
                sh_ms[tid] = (tid < n_c) ? ex_ms[(size_t)ex * CAP + base + tid] : -1;
            }
            __syncthreads();

            int a_u4_row = I >> 4;
            int total_a_u4 = n_c * a_u4_row;
            for (int idx = tid; idx < total_a_u4; idx += 128) {
                int r = idx / a_u4_row, c4 = idx - r * a_u4_row;
                int ms = sh_ms[r];
                *reinterpret_cast<uint4*>(smA + r * I + (c4 << 4)) =
                    *reinterpret_cast<const uint4*>(act_q + (size_t)ms * I + (c4 << 4));
            }
            int total_sf = n_c * (k_sf >> 1);
            for (int idx = tid; idx < total_sf; idx += 128) {
                int r = idx / (k_sf >> 1), c2 = idx - r * (k_sf >> 1);
                int ms = sh_ms[r];
                *reinterpret_cast<uint16_t*>(smSFA + r * k_sf + (c2 << 1)) =
                    *reinterpret_cast<const uint16_t*>(act_sf + (size_t)ms * k_sf + (c2 << 1));
            }
            __syncthreads();

            float d0[4] = {0.f, 0.f, 0.f, 0.f};
            float d1[4] = {0.f, 0.f, 0.f, 0.f};

            auto run_step = [&](int st, uint4 u0, uint4 u1, uint16_t sf0, uint16_t sf1) {
                uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
                unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
                unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);

                int kb = st * 64, ksf = st * 2;
                const uint8_t* a_r0 = smA + group * I + kb;
                const uint8_t* a_r1 = (MAX_C > 8) ? (smA + (group + 8) * I + kb) : a_r0;
                {
                    uint32_t a0 = (group < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + t4 * 4) : 0u;
                    uint32_t a1 = (MAX_C > 8 && group + 8 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + t4 * 4) : 0u;
                    uint32_t a2 = (group < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 16 + t4 * 4) : 0u;
                    uint32_t a3 = (MAX_C > 8 && group + 8 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 16 + t4 * 4) : 0u;
                    uint32_t sfa = (t4 == 0 && group < n_c) ? (uint32_t)smSFA[group * k_sf + ksf]
                                 : ((MAX_C > 8 && t4 == 1 && group + 8 < n_c) ? (uint32_t)smSFA[(group + 8) * k_sf + ksf] : 0u);
                    mma_mxfp8_m16n8k32(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_0, b1_0, sfa, (uint32_t)(sf0 & 0xFFu));
                    mma_mxfp8_m16n8k32(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, c0_0, c1_0, sfa, (uint32_t)(sf1 & 0xFFu));
                }
                {
                    uint32_t a0 = (group < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 32 + t4 * 4) : 0u;
                    uint32_t a1 = (MAX_C > 8 && group + 8 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 32 + t4 * 4) : 0u;
                    uint32_t a2 = (group < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 48 + t4 * 4) : 0u;
                    uint32_t a3 = (MAX_C > 8 && group + 8 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 48 + t4 * 4) : 0u;
                    uint32_t sfa = (t4 == 0 && group < n_c) ? (uint32_t)smSFA[group * k_sf + ksf + 1]
                                 : ((MAX_C > 8 && t4 == 1 && group + 8 < n_c) ? (uint32_t)smSFA[(group + 8) * k_sf + ksf + 1] : 0u);
                    mma_mxfp8_m16n8k32(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_1, b1_1, sfa, (uint32_t)(sf0 >> 8));
                    mma_mxfp8_m16n8k32(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, c0_1, c1_1, sfa, (uint32_t)(sf1 >> 8));
                }
            };

            uint4 u0a_cur = ok0 ? load_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint4 u1a_cur = ok1 ? load_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint16_t sf0a_cur = (t4 == 0 && ok0) ? load_u16(wsf_r0) : 0u;
            uint16_t sf1a_cur = (t4 == 0 && ok1) ? load_u16(wsf_r1) : 0u;
            uint4 u0b_cur = (n_steps >= 2 && ok0) ? load_u4(w_r0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint4 u1b_cur = (n_steps >= 2 && ok1) ? load_u4(w_r1 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint16_t sf0b_cur = (n_steps >= 2 && t4 == 0 && ok0) ? load_u16(wsf_r0 + 2) : 0u;
            uint16_t sf1b_cur = (n_steps >= 2 && t4 == 0 && ok1) ? load_u16(wsf_r1 + 2) : 0u;

            #pragma unroll 1
            for (int step = 0; step + 1 < n_steps; step += 2) {
                int kb_n0 = (step + 2) * 64, ksf_n0 = (step + 2) * 2;
                uint4 u0a_nxt, u1a_nxt, u0b_nxt, u1b_nxt;
                uint16_t sf0a_nxt = 0u, sf1a_nxt = 0u, sf0b_nxt = 0u, sf1b_nxt = 0u;
                if (step + 2 < n_steps) {
                    u0a_nxt = ok0 ? load_u4(w_r0 + kb_n0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    u1a_nxt = ok1 ? load_u4(w_r1 + kb_n0 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    sf0a_nxt = (t4 == 0 && ok0) ? load_u16(wsf_r0 + ksf_n0) : 0u;
                    sf1a_nxt = (t4 == 0 && ok1) ? load_u16(wsf_r1 + ksf_n0) : 0u;
                }
                if (step + 3 < n_steps) {
                    u0b_nxt = ok0 ? load_u4(w_r0 + kb_n0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    u1b_nxt = ok1 ? load_u4(w_r1 + kb_n0 + 64 + t4 * 16) : make_uint4(0, 0, 0, 0);
                    sf0b_nxt = (t4 == 0 && ok0) ? load_u16(wsf_r0 + ksf_n0 + 2) : 0u;
                    sf1b_nxt = (t4 == 0 && ok1) ? load_u16(wsf_r1 + ksf_n0 + 2) : 0u;
                }
                run_step(step, u0a_cur, u1a_cur, sf0a_cur, sf1a_cur);
                run_step(step + 1, u0b_cur, u1b_cur, sf0b_cur, sf1b_cur);
                u0a_cur = u0a_nxt; u1a_cur = u1a_nxt; sf0a_cur = sf0a_nxt; sf1a_cur = sf1a_nxt;
                u0b_cur = u0b_nxt; u1b_cur = u1b_nxt; sf0b_cur = sf0b_nxt; sf1b_cur = sf1b_nxt;
            }
            if (n_steps & 1) {
                run_step(n_steps - 1, u0a_cur, u1a_cur, sf0a_cur, sf1a_cur);
            }

            int ms0 = sh_ms[group];
            int col0 = row0 + t4 * 2, col1 = row0 + 8 + t4 * 2;
            if (ms0 >= 0) {
                if (col0 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms0 * H + col0) = __float22bfloat162_rn(make_float2(d0[0], d0[1]));
                if (col1 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms0 * H + col1) = __float22bfloat162_rn(make_float2(d1[0], d1[1]));
            }
            if constexpr (MAX_C > 8) {
                int ms1 = sh_ms[group + 8];
                if (ms1 >= 0) {
                    if (col0 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms1 * H + col0) = __float22bfloat162_rn(make_float2(d0[2], d0[3]));
                    if (col1 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms1 * H + col1) = __float22bfloat162_rn(make_float2(d1[2], d1[3]));
                }
            }
            __syncthreads();
        }
    }

    // Single-weight-read MXFP8 FC1 decode for M=17..64 (BK=256 smA: 64*264B = 16.9 KB -> 4 CTAs/SM!)
    template <int MT, bool STREAM_W>
    __global__ void mxfp8_fc1_reg_v3_kernel(
        const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf,
        const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_tok, const int32_t* __restrict__ ex_ms,
        const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
        const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_sf,
        int s_rows_per_ex, int s_row_div, __nv_bfloat16* __restrict__ act_out,
        int I, int K, int CAP, float gate_cap, float up_cap
    ) {
        constexpr int MAX_C = MT * 16;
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
        int k_sf = K >> 5, n_steps = K >> 6;

        __shared__ __align__(128) uint8_t smA[MAX_C][256];
        __shared__ __align__(128) uint8_t smSFA[MAX_C][8];
        __shared__ int32_t sh_tok[MAX_C];
        __shared__ int32_t sh_ms[MAX_C];

        size_t w_ex_off = (size_t)ex * (2 * I) * K;
        size_t sf_ex_off = (size_t)ex * s_rows_per_ex * k_sf;

        int row0 = (pair_base + warp * 8) * 2;
        bool ok0 = (row0 + group) < 2 * I;
        bool ok1 = (row0 + 8 + group) < 2 * I;
        const uint8_t* w_r0 = w13 + w_ex_off + (size_t)(ok0 ? (row0 + group) : 0) * K;
        const uint8_t* w_r1 = w13 + w_ex_off + (size_t)(ok1 ? (row0 + 8 + group) : 0) * K;
        const uint8_t* wsf_r0 = w13_sf + sf_ex_off + (size_t)(ok0 ? ((row0 + group) / s_row_div) : 0) * k_sf;
        const uint8_t* wsf_r1 = w13_sf + sf_ex_off + (size_t)(ok1 ? ((row0 + 8 + group) / s_row_div) : 0) * k_sf;

        auto load_u4 = [](const void* p) -> uint4 {
            return STREAM_W ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
        };
        auto load_u16 = [](const void* p) -> uint16_t {
            return __ldg(reinterpret_cast<const uint16_t*>(p));
        };

        for (int base = 0; base < cnt; base += MAX_C) {
            int n_c = cnt - base;
            if (n_c > MAX_C) n_c = MAX_C;
            if (tid < MAX_C) {
                if (tid < n_c) {
                    sh_tok[tid] = ex_tok[(size_t)ex * CAP + base + tid];
                    sh_ms[tid] = ex_ms[(size_t)ex * CAP + base + tid];
                } else {
                    sh_tok[tid] = -1; sh_ms[tid] = -1;
                }
            }
            __syncthreads();

            float d0[MT][4], d1[MT][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                for (int t = 0; t < 4; ++t) { d0[mt][t] = 0.f; d1[mt][t] = 0.f; }

            auto stage_a_tile = [&](int kb0, int ksf0) {
                int rem_kb = K - kb0;
                int t_u4 = (rem_kb >= 256) ? 16 : (rem_kb >> 4);
                int tot_a = n_c * t_u4;
                for (int idx = tid; idx < tot_a; idx += 128) {
                    int r = idx / t_u4, c4 = idx - r * t_u4;
                    int tok = sh_tok[r];
                    *reinterpret_cast<uint4*>(&smA[r][c4 << 4]) =
                        *reinterpret_cast<const uint4*>(x_q + (size_t)tok * K + kb0 + (c4 << 4));
                }
                int rem_sf = k_sf - ksf0;
                int t_sf = (rem_sf >= 8) ? 4 : (rem_sf >> 1);
                int tot_sf = n_c * t_sf;
                for (int idx = tid; idx < tot_sf; idx += 128) {
                    int r = idx / t_sf, c2 = idx - r * t_sf;
                    int tok = sh_tok[r];
                    *reinterpret_cast<uint16_t*>(&smSFA[r][c2 << 1]) =
                        *reinterpret_cast<const uint16_t*>(x_sf + (size_t)tok * k_sf + ksf0 + (c2 << 1));
                }
            };

            uint4 u0_cur = ok0 ? load_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint4 u1_cur = ok1 ? load_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint16_t sf0_cur = (t4 == 0 && ok0) ? load_u16(wsf_r0) : 0u;
            uint16_t sf1_cur = (t4 == 0 && ok1) ? load_u16(wsf_r1) : 0u;
            stage_a_tile(0, 0);
            __syncthreads();

            #pragma unroll 1
            for (int step = 0; step < n_steps; ++step) {
                int kb_next = (step + 1) * 64;
                int ksf_next = (step + 1) * 2;
                uint4 u0_nxt, u1_nxt;
                uint16_t sf0_nxt = 0u, sf1_nxt = 0u;
                if (step + 1 < n_steps) {
                    u0_nxt = ok0 ? load_u4(w_r0 + kb_next + t4 * 16) : make_uint4(0, 0, 0, 0);
                    u1_nxt = ok1 ? load_u4(w_r1 + kb_next + t4 * 16) : make_uint4(0, 0, 0, 0);
                    sf0_nxt = (t4 == 0 && ok0) ? load_u16(wsf_r0 + ksf_next) : 0u;
                    sf1_nxt = (t4 == 0 && ok1) ? load_u16(wsf_r1 + ksf_next) : 0u;
                }
                uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
                unpack_b64_quad(u0_cur, lane, t4, b0_0, b1_0, b0_1, b1_1);
                unpack_b64_quad(u1_cur, lane, t4, c0_0, c1_0, c0_1, c1_1);

                int s_loc = step & 3;
                int kb_loc = s_loc * 64, ksf_loc = s_loc * 2;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt * 16 < n_c) {
                        int r0 = mt * 16 + group, r1 = r0 + 8;
                        bool v0 = (r0 < n_c), v1 = (r1 < n_c);
                        const uint8_t* a_r0 = &smA[r0][kb_loc];
                        const uint8_t* a_r1 = &smA[r1][kb_loc];
                        {
                            uint32_t a0 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + t4 * 4) : 0u;
                            uint32_t a1 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + t4 * 4) : 0u;
                            uint32_t a2 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + 16 + t4 * 4) : 0u;
                            uint32_t a3 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + 16 + t4 * 4) : 0u;
                            uint32_t sfa = (t4 == 0 && v0) ? (uint32_t)smSFA[r0][ksf_loc]
                                         : ((t4 == 1 && v1) ? (uint32_t)smSFA[r1][ksf_loc] : 0u);
                            mma_mxfp8_m16n8k32(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_0, b1_0, sfa, (uint32_t)(sf0_cur & 0xFFu));
                            mma_mxfp8_m16n8k32(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_0, c1_0, sfa, (uint32_t)(sf1_cur & 0xFFu));
                        }
                        {
                            uint32_t a0 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + 32 + t4 * 4) : 0u;
                            uint32_t a1 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + 32 + t4 * 4) : 0u;
                            uint32_t a2 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + 48 + t4 * 4) : 0u;
                            uint32_t a3 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + 48 + t4 * 4) : 0u;
                            uint32_t sfa = (t4 == 0 && v0) ? (uint32_t)smSFA[r0][ksf_loc + 1]
                                         : ((t4 == 1 && v1) ? (uint32_t)smSFA[r1][ksf_loc + 1] : 0u);
                            mma_mxfp8_m16n8k32(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_1, b1_1, sfa, (uint32_t)(sf0_cur >> 8));
                            mma_mxfp8_m16n8k32(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_1, c1_1, sfa, (uint32_t)(sf1_cur >> 8));
                        }
                    }
                }
                u0_cur = u0_nxt;
                u1_cur = u1_nxt;
                sf0_cur = sf0_nxt;
                sf1_cur = sf1_nxt;
                if (s_loc == 3 && (step + 1) < n_steps) {
                    __syncthreads();
                    stage_a_tile(kb_next, ksf_next);
                    __syncthreads();
                }
            }

            int col0 = pair_base + warp * 8 + t4, col1 = col0 + 4;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt * 16 < n_c) {
                    int r0 = mt * 16 + group, r1 = r0 + 8;
                    int ms0 = sh_ms[r0];
                    if (ms0 >= 0) {
                        if (col0 < I) act_out[(size_t)ms0 * I + col0] = __float2bfloat16(softcap_swiglu_f32(d0[mt][0], d0[mt][1], gate_cap, up_cap));
                        if (col1 < I) act_out[(size_t)ms0 * I + col1] = __float2bfloat16(softcap_swiglu_f32(d1[mt][0], d1[mt][1], gate_cap, up_cap));
                    }
                    int ms1 = sh_ms[r1];
                    if (ms1 >= 0) {
                        if (col0 < I) act_out[(size_t)ms1 * I + col0] = __float2bfloat16(softcap_swiglu_f32(d0[mt][2], d0[mt][3], gate_cap, up_cap));
                        if (col1 < I) act_out[(size_t)ms1 * I + col1] = __float2bfloat16(softcap_swiglu_f32(d1[mt][2], d1[mt][3], gate_cap, up_cap));
                    }
                }
            }
            if (base + MAX_C < cnt) __syncthreads();
        }
    }

    // Single-weight-read MXFP8 FC2 decode for M=17..64 (BK=256 smA, bf16 down_out)
    template <int MT, bool STREAM_W>
    __global__ void mxfp8_fc2_reg_v3_kernel(
        const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_sf,
        const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_ms,
        const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
        const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_sf,
        int s_rows_per_ex, int s_row_div, __nv_bfloat16* __restrict__ down_out,
        int H, int I, int CAP
    ) {
        constexpr int MAX_C = MT * 16;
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
        int k_sf = I >> 5, n_steps = I >> 6;

        __shared__ __align__(128) uint8_t smA[MAX_C][256];
        __shared__ __align__(128) uint8_t smSFA[MAX_C][8];
        __shared__ int32_t sh_ms[MAX_C];

        size_t w_ex_off = (size_t)ex * H * I;
        size_t sf_ex_off = (size_t)ex * s_rows_per_ex * k_sf;

        int row0 = h0 + warp * 16;
        bool ok0 = (row0 + group) < H;
        bool ok1 = (row0 + 8 + group) < H;
        const uint8_t* w_r0 = w2 + w_ex_off + (size_t)(ok0 ? (row0 + group) : 0) * I;
        const uint8_t* w_r1 = w2 + w_ex_off + (size_t)(ok1 ? (row0 + 8 + group) : 0) * I;
        const uint8_t* wsf_r0 = w2_sf + sf_ex_off + (size_t)(ok0 ? ((row0 + group) / s_row_div) : 0) * k_sf;
        const uint8_t* wsf_r1 = w2_sf + sf_ex_off + (size_t)(ok1 ? ((row0 + 8 + group) / s_row_div) : 0) * k_sf;

        auto load_u4 = [](const void* p) -> uint4 {
            return STREAM_W ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
        };
        auto load_u16 = [](const void* p) -> uint16_t {
            return __ldg(reinterpret_cast<const uint16_t*>(p));
        };

        for (int base = 0; base < cnt; base += MAX_C) {
            int n_c = cnt - base;
            if (n_c > MAX_C) n_c = MAX_C;
            if (tid < MAX_C) {
                sh_ms[tid] = (tid < n_c) ? ex_ms[(size_t)ex * CAP + base + tid] : -1;
            }
            __syncthreads();

            float d0[MT][4], d1[MT][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                for (int t = 0; t < 4; ++t) { d0[mt][t] = 0.f; d1[mt][t] = 0.f; }

            auto stage_a_tile = [&](int kb0, int ksf0) {
                int rem_kb = I - kb0;
                int t_u4 = (rem_kb >= 256) ? 16 : (rem_kb >> 4);
                int tot_a = n_c * t_u4;
                for (int idx = tid; idx < tot_a; idx += 128) {
                    int r = idx / t_u4, c4 = idx - r * t_u4;
                    int ms = sh_ms[r];
                    *reinterpret_cast<uint4*>(&smA[r][c4 << 4]) =
                        *reinterpret_cast<const uint4*>(act_q + (size_t)ms * I + kb0 + (c4 << 4));
                }
                int rem_sf = k_sf - ksf0;
                int t_sf = (rem_sf >= 8) ? 4 : (rem_sf >> 1);
                int tot_sf = n_c * t_sf;
                for (int idx = tid; idx < tot_sf; idx += 128) {
                    int r = idx / t_sf, c2 = idx - r * t_sf;
                    int ms = sh_ms[r];
                    *reinterpret_cast<uint16_t*>(&smSFA[r][c2 << 1]) =
                        *reinterpret_cast<const uint16_t*>(act_sf + (size_t)ms * k_sf + ksf0 + (c2 << 1));
                }
            };

            uint4 u0_cur = ok0 ? load_u4(w_r0 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint4 u1_cur = ok1 ? load_u4(w_r1 + t4 * 16) : make_uint4(0, 0, 0, 0);
            uint16_t sf0_cur = (t4 == 0 && ok0) ? load_u16(wsf_r0) : 0u;
            uint16_t sf1_cur = (t4 == 0 && ok1) ? load_u16(wsf_r1) : 0u;
            stage_a_tile(0, 0);
            __syncthreads();

            #pragma unroll 1
            for (int step = 0; step < n_steps; ++step) {
                int kb_next = (step + 1) * 64;
                int ksf_next = (step + 1) * 2;
                uint4 u0_nxt, u1_nxt;
                uint16_t sf0_nxt = 0u, sf1_nxt = 0u;
                if (step + 1 < n_steps) {
                    u0_nxt = ok0 ? load_u4(w_r0 + kb_next + t4 * 16) : make_uint4(0, 0, 0, 0);
                    u1_nxt = ok1 ? load_u4(w_r1 + kb_next + t4 * 16) : make_uint4(0, 0, 0, 0);
                    sf0_nxt = (t4 == 0 && ok0) ? load_u16(wsf_r0 + ksf_next) : 0u;
                    sf1_nxt = (t4 == 0 && ok1) ? load_u16(wsf_r1 + ksf_next) : 0u;
                }
                uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
                unpack_b64_quad(u0_cur, lane, t4, b0_0, b1_0, b0_1, b1_1);
                unpack_b64_quad(u1_cur, lane, t4, c0_0, c1_0, c0_1, c1_1);

                int s_loc = step & 3;
                int kb_loc = s_loc * 64, ksf_loc = s_loc * 2;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt * 16 < n_c) {
                        int r0 = mt * 16 + group, r1 = r0 + 8;
                        bool v0 = (r0 < n_c), v1 = (r1 < n_c);
                        const uint8_t* a_r0 = &smA[r0][kb_loc];
                        const uint8_t* a_r1 = &smA[r1][kb_loc];
                        {
                            uint32_t a0 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + t4 * 4) : 0u;
                            uint32_t a1 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + t4 * 4) : 0u;
                            uint32_t a2 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + 16 + t4 * 4) : 0u;
                            uint32_t a3 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + 16 + t4 * 4) : 0u;
                            uint32_t sfa = (t4 == 0 && v0) ? (uint32_t)smSFA[r0][ksf_loc]
                                         : ((t4 == 1 && v1) ? (uint32_t)smSFA[r1][ksf_loc] : 0u);
                            mma_mxfp8_m16n8k32(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_0, b1_0, sfa, (uint32_t)(sf0_cur & 0xFFu));
                            mma_mxfp8_m16n8k32(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_0, c1_0, sfa, (uint32_t)(sf1_cur & 0xFFu));
                        }
                        {
                            uint32_t a0 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + 32 + t4 * 4) : 0u;
                            uint32_t a1 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + 32 + t4 * 4) : 0u;
                            uint32_t a2 = v0 ? *reinterpret_cast<const uint32_t*>(a_r0 + 48 + t4 * 4) : 0u;
                            uint32_t a3 = v1 ? *reinterpret_cast<const uint32_t*>(a_r1 + 48 + t4 * 4) : 0u;
                            uint32_t sfa = (t4 == 0 && v0) ? (uint32_t)smSFA[r0][ksf_loc + 1]
                                         : ((t4 == 1 && v1) ? (uint32_t)smSFA[r1][ksf_loc + 1] : 0u);
                            mma_mxfp8_m16n8k32(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_1, b1_1, sfa, (uint32_t)(sf0_cur >> 8));
                            mma_mxfp8_m16n8k32(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_1, c1_1, sfa, (uint32_t)(sf1_cur >> 8));
                        }
                    }
                }
                u0_cur = u0_nxt;
                u1_cur = u1_nxt;
                sf0_cur = sf0_nxt;
                sf1_cur = sf1_nxt;
                if (s_loc == 3 && (step + 1) < n_steps) {
                    __syncthreads();
                    stage_a_tile(kb_next, ksf_next);
                    __syncthreads();
                }
            }

            int col0 = row0 + t4 * 2, col1 = row0 + 8 + t4 * 2;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt * 16 < n_c) {
                    int r0 = mt * 16 + group, r1 = r0 + 8;
                    int ms0 = sh_ms[r0];
                    if (ms0 >= 0) {
                        if (col0 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms0 * H + col0) = __float22bfloat162_rn(make_float2(d0[mt][0], d0[mt][1]));
                        if (col1 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms0 * H + col1) = __float22bfloat162_rn(make_float2(d1[mt][0], d1[mt][1]));
                    }
                    int ms1 = sh_ms[r1];
                    if (ms1 >= 0) {
                        if (col0 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms1 * H + col0) = __float22bfloat162_rn(make_float2(d0[mt][2], d0[mt][3]));
                        if (col1 + 1 < H) *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms1 * H + col1) = __float22bfloat162_rn(make_float2(d1[mt][2], d1[mt][3]));
                    }
                }
            }
            if (base + MAX_C < cnt) __syncthreads();
        }
    }

    // Vectorized uint4 BK=64 deterministic row-invariant split-K BF16 MMA (4x fewer barriers & 4x wider loads!)
    template <int M_TILES>
    __global__ void bf16_splitk_part_kernel(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        float* __restrict__ partial,
        int M, int N, int K, int SK
    ) {
        int n0 = blockIdx.x * 16;
        int sk = blockIdx.y;
        int tid = threadIdx.x;  // 0..63 (2 warps)
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;

        int total_steps = K >> 6;  // BK = 64
        int s0 = (total_steps * sk) / SK;
        int s1 = (total_steps * (sk + 1)) / SK;

        int row_w = n0 + warp * 8 + group;
        bool ok_w = row_w < N;
        const __nv_bfloat16* wp = W + (size_t)(ok_w ? row_w : 0) * K;

        float acc[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

        __shared__ __align__(128) __nv_bfloat16 smX[M_TILES * 16][64];

        for (int st = s0; st < s1; ++st) {
            int k0 = st << 6;
            constexpr int X_TOT = M_TILES * 16 * 8;
            for (int idx = tid; idx < X_TOT; idx += 64) {
                int r = idx >> 3;
                int c = (idx & 7) << 3;
                int cs = c ^ ((r & 7) << 3);
                *reinterpret_cast<uint4*>(&smX[r][cs]) = (r < M)
                    ? *reinterpret_cast<const uint4*>(X + (size_t)r * K + k0 + c)
                    : make_uint4(0, 0, 0, 0);
            }
            uint4 ua = ok_w ? ld_cs_u4(wp + k0 + t4 * 8) : make_uint4(0, 0, 0, 0);
            uint4 ub = ok_w ? ld_cs_u4(wp + k0 + 32 + t4 * 8) : make_uint4(0, 0, 0, 0);
            __syncthreads();

            uint32_t ba[4], bb[4];
            unpack_b64_quad(ua, lane, t4, ba[0], ba[1], ba[2], ba[3]);
            unpack_b64_quad(ub, lane, t4, bb[0], bb[1], bb[2], bb[3]);

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int kk0 = ks * 16, kk1 = kk0 + 8;
                int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
                int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
                uint32_t b0 = (ks < 2) ? ba[ks * 2] : bb[(ks - 2) * 2];
                uint32_t b1 = (ks < 2) ? ba[ks * 2 + 1] : bb[(ks - 2) * 2 + 1];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int r0 = mt * 16 + group, r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smX[r0][o0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smX[r1][o0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smX[r0][o1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smX[r1][o1]);
                    mma_bf16_m16n8k16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        float* p_out = partial + (size_t)sk * M * N;
        int c = n0 + warp * 8 + t4 * 2;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group, r1 = r0 + 8;
            if (r0 < M) {
                if (c < N) p_out[(size_t)r0 * N + c] = acc[mt][0];
                if (c + 1 < N) p_out[(size_t)r0 * N + c + 1] = acc[mt][1];
            }
            if (r1 < M) {
                if (c < N) p_out[(size_t)r1 * N + c] = acc[mt][2];
                if (c + 1 < N) p_out[(size_t)r1 * N + c + 1] = acc[mt][3];
            }
        }
    }

    __global__ void bf16_splitk_reduce_kernel(
        const float* __restrict__ partial,
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int MN, int SK, float softcap
    ) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= MN) return;
        float s = 0.0f;
        for (int k = 0; k < SK; ++k) s += partial[(size_t)k * MN + idx];
        if (softcap > 0.0f) s = tanhf(s / softcap) * softcap;
        if (out_f32) out_f32[idx] = s;
        else out_bf16[idx] = __float2bfloat16(s);
    }

    // Batched B=2 or B=3 split-K BF16 MMA (collapses 3x msg down_m or 2x MLP down_h/down_m into 1 exact wave!)
    template <int M_TILES>
    __global__ void bf16_splitk_part_multi_kernel(
        const __nv_bfloat16* __restrict__ x0,
        const __nv_bfloat16* __restrict__ x1,
        const __nv_bfloat16* __restrict__ x2,
        const __nv_bfloat16* __restrict__ w0,
        const __nv_bfloat16* __restrict__ w1,
        const __nv_bfloat16* __restrict__ w2,
        float* __restrict__ partial,
        int M, int N, int K, int SK
    ) {
        int n0 = blockIdx.x * 16;
        int sk = blockIdx.y;
        int bg = blockIdx.z;
        int tid = threadIdx.x;  // 0..63 (2 warps)
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;

        const __nv_bfloat16* X = (bg == 0) ? x0 : ((bg == 1) ? x1 : x2);
        const __nv_bfloat16* W = (bg == 0) ? w0 : ((bg == 1) ? w1 : w2);

        int total_steps = K >> 6;
        int s0 = (total_steps * sk) / SK;
        int s1 = (total_steps * (sk + 1)) / SK;

        int row_w = n0 + warp * 8 + group;
        bool ok_w = row_w < N;
        const __nv_bfloat16* wp = W + (size_t)(ok_w ? row_w : 0) * K;

        float acc[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

        __shared__ __align__(128) __nv_bfloat16 smX[M_TILES * 16][64];

        for (int st = s0; st < s1; ++st) {
            int k0 = st << 6;
            constexpr int X_TOT = M_TILES * 16 * 8;
            for (int idx = tid; idx < X_TOT; idx += 64) {
                int r = idx >> 3;
                int c = (idx & 7) << 3;
                int cs = c ^ ((r & 7) << 3);
                *reinterpret_cast<uint4*>(&smX[r][cs]) = (r < M)
                    ? *reinterpret_cast<const uint4*>(X + (size_t)r * K + k0 + c)
                    : make_uint4(0, 0, 0, 0);
            }
            uint4 ua = ok_w ? ld_cs_u4(wp + k0 + t4 * 8) : make_uint4(0, 0, 0, 0);
            uint4 ub = ok_w ? ld_cs_u4(wp + k0 + 32 + t4 * 8) : make_uint4(0, 0, 0, 0);
            __syncthreads();

            uint32_t ba[4], bb[4];
            unpack_b64_quad(ua, lane, t4, ba[0], ba[1], ba[2], ba[3]);
            unpack_b64_quad(ub, lane, t4, bb[0], bb[1], bb[2], bb[3]);

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int kk0 = ks * 16, kk1 = kk0 + 8;
                int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
                int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
                uint32_t b0 = (ks < 2) ? ba[ks * 2] : bb[(ks - 2) * 2];
                uint32_t b1 = (ks < 2) ? ba[ks * 2 + 1] : bb[(ks - 2) * 2 + 1];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int r0 = mt * 16 + group, r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smX[r0][o0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smX[r1][o0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smX[r0][o1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smX[r1][o1]);
                    mma_bf16_m16n8k16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        float* p_out = partial + ((size_t)bg * SK + sk) * M * N;
        int c = n0 + warp * 8 + t4 * 2;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group, r1 = r0 + 8;
            if (r0 < M) {
                if (c < N) p_out[(size_t)r0 * N + c] = acc[mt][0];
                if (c + 1 < N) p_out[(size_t)r0 * N + c + 1] = acc[mt][1];
            }
            if (r1 < M) {
                if (c < N) p_out[(size_t)r1 * N + c] = acc[mt][2];
                if (c + 1 < N) p_out[(size_t)r1 * N + c + 1] = acc[mt][3];
            }
        }
    }

    __global__ void bf16_splitk_reduce_multi_kernel(
        const float* __restrict__ partial,
        __nv_bfloat16* __restrict__ out_bf16,
        int B, int MN, int SK
    ) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= B * MN) return;
        int bg = idx / MN;
        int loc = idx - bg * MN;
        float s = 0.0f;
        for (int k = 0; k < SK; ++k) s += partial[((size_t)bg * SK + k) * MN + loc];
        out_bf16[idx] = __float2bfloat16(s);
    }

    // Zero-malloc fused commit kernels for Inkling2 short-conv state & SWA KV ring
    __global__ void commit_sconv1_kernel(
        float* __restrict__ sec,         // [S, C]
        const float* __restrict__ sc,    // [ROWS, C]
        const int64_t* __restrict__ cols,// [S]
        int S, int C
    ) {
        int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= C) return;
        float v[4];
        for (int j = 0; j < S; ++j) {
            int src = (int)cols[j];
            v[j] = (src < S) ? sec[(size_t)src * C + c] : sc[(size_t)(src - S) * C + c];
        }
        for (int j = 0; j < S; ++j) sec[(size_t)j * C + c] = v[j];
    }

    __global__ void commit_attn_visit_kernel(
        float* __restrict__ ks, const float* __restrict__ ksc,
        float* __restrict__ vs, const float* __restrict__ vsc,
        float* __restrict__ as_, const float* __restrict__ asc,
        const int64_t* __restrict__ cols,
        __nv_bfloat16* __restrict__ k_ring, const __nv_bfloat16* __restrict__ bk,
        __nv_bfloat16* __restrict__ v_ring, const __nv_bfloat16* __restrict__ bv,
        const int64_t* __restrict__ idx, const int64_t* __restrict__ dst,
        int S, int Ck, int H, int Hk, int W, int bk_rows, int D, int n_keep, bool has_swa
    ) {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        int kind = blockIdx.y;
        if (kind == 0) {
            if (tid >= Ck) return;
            float vk[4], vv[4];
            for (int j = 0; j < S; ++j) {
                int src = (int)cols[j];
                vk[j] = (src < S) ? ks[(size_t)src * Ck + tid] : ksc[(size_t)(src - S) * Ck + tid];
                vv[j] = (src < S) ? vs[(size_t)src * Ck + tid] : vsc[(size_t)(src - S) * Ck + tid];
            }
            for (int j = 0; j < S; ++j) {
                ks[(size_t)j * Ck + tid] = vk[j];
                vs[(size_t)j * Ck + tid] = vv[j];
            }
        } else if (kind == 1) {
            if (tid >= H) return;
            float va[4];
            for (int j = 0; j < S; ++j) {
                int src = (int)cols[j];
                va[j] = (src < S) ? as_[(size_t)src * H + tid] : asc[(size_t)(src - S) * H + tid];
            }
            for (int j = 0; j < S; ++j) as_[(size_t)j * H + tid] = va[j];
        } else if (has_swa) {
            // Copy n_keep rows of [Hk, D] for BOTH K and V in uint4 chunks (8 bf16 = 16B)
            int d_vec = D >> 3;
            int total = Hk * n_keep * d_vec;
            if (tid >= total) return;
            int dv = tid % d_vec;
            int rem = tid / d_vec;
            int ni = rem % n_keep;
            int h = rem / n_keep;
            int src_r = (int)idx[ni];
            int dst_r = (int)(dst[ni] % (int64_t)W);
            size_t s_off = ((size_t)h * bk_rows + src_r) * D + (dv << 3);
            size_t d_off = ((size_t)h * W + dst_r) * D + (dv << 3);
            *reinterpret_cast<uint4*>(k_ring + d_off) = *reinterpret_cast<const uint4*>(bk + s_off);
            *reinterpret_cast<uint4*>(v_ring + d_off) = *reinterpret_cast<const uint4*>(bv + s_off);
        }
    }

    // =========================================================================
    // 6. Vectorized msg_mix_rms + Fast inv_rms_pair (for algebraic BF16 msg_gate)
    // =========================================================================
    __device__ __forceinline__ float block_sum128(float v, float* sh) {
        int lane = threadIdx.x & 31;
        int warp = threadIdx.x >> 5;
        v = warp_sum32(v);
        if (lane == 0) sh[warp] = v;
        __syncthreads();
        float x = (lane < 4) ? sh[lane] : 0.0f;
        float tot = warp_sum32(x);
        __syncthreads();
        return tot;
    }

    __device__ __forceinline__ void load8(const void* base, size_t off, bool is_f32, float* dst) {
        if (is_f32) {
            const float4* p = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(base) + off);
            float4 a = p[0], b = p[1];
            dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
            dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
        } else {
            uint4 u = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(base) + off);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                dst[2 * j] = f.x; dst[2 * j + 1] = f.y;
            }
        }
    }

    __global__ void inv_rms_rows_kernel(
        const void* __restrict__ x_ptr, bool x_f32,
        __nv_bfloat16* __restrict__ inv_out,  // [M]
        int M, int H, float eps
    ) {
        // 4 warps per block = 4 rows per block -> coalesced 16B loads!
        int row = blockIdx.x * 4 + (threadIdx.x >> 5);
        int lane = threadIdx.x & 31;
        if (row >= M) return;
        size_t off = (size_t)row * H;
        float sq = 0.0f;
        for (int c = lane * 8; c < H; c += 32 * 8) {
            float v[8];
            load8(x_ptr, off + c, x_f32, v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sq = fmaf(v[j], v[j], sq);
        }
        sq = warp_sum32(sq);
        if (lane == 0) inv_out[row] = __float2bfloat16(rsqrtf(sq / (float)H + eps));
    }

    __global__ void inv_rms_pair_kernel(
        const void* __restrict__ h_ptr, bool h_f32,
        const void* __restrict__ m_ptr, bool m_f32,
        __nv_bfloat16* __restrict__ inv_h,    // [M]
        __nv_bfloat16* __restrict__ inv_m,    // [M]
        int M, int H, float eps
    ) {
        int row = blockIdx.x * 4 + (threadIdx.x >> 5);
        int lane = threadIdx.x & 31;
        if (row >= M) return;
        size_t off = (size_t)row * H;
        float sqh = 0.0f, sqm = 0.0f;
        for (int c = lane * 8; c < H; c += 32 * 8) {
            float hv[8], mv[8];
            load8(h_ptr, off + c, h_f32, hv);
            load8(m_ptr, off + c, m_f32, mv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sqh = fmaf(hv[j], hv[j], sqh);
                sqm = fmaf(mv[j], mv[j], sqm);
            }
        }
        sqh = warp_sum32(sqh);
        sqm = warp_sum32(sqm);
        if (lane == 0) {
            inv_h[row] = __float2bfloat16(rsqrtf(sqh / (float)H + eps));
            inv_m[row] = __float2bfloat16(rsqrtf(sqm / (float)H + eps));
        }
    }

    __global__ void inv_rms_quad_kernel(
        const __nv_bfloat16* __restrict__ h_ptr,
        const __nv_bfloat16* __restrict__ q_ptr,
        const __nv_bfloat16* __restrict__ k_ptr,
        const __nv_bfloat16* __restrict__ v_ptr,
        __nv_bfloat16* __restrict__ inv_h,
        __nv_bfloat16* __restrict__ inv_q,
        __nv_bfloat16* __restrict__ inv_k,
        __nv_bfloat16* __restrict__ inv_v,
        int M, int H, float eps
    ) {
        int row = blockIdx.x * 4 + (threadIdx.x >> 5);
        int lane = threadIdx.x & 31;
        if (row >= M) return;
        size_t off = (size_t)row * H;
        float sqh = 0.0f, sqq = 0.0f, sqk = 0.0f, sqv = 0.0f;
        for (int c = lane * 8; c < H; c += 32 * 8) {
            float hv[8], qv[8], kv[8], vv[8];
            load8(h_ptr, off + c, false, hv);
            load8(q_ptr, off + c, false, qv);
            load8(k_ptr, off + c, false, kv);
            load8(v_ptr, off + c, false, vv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sqh = fmaf(hv[j], hv[j], sqh);
                sqq = fmaf(qv[j], qv[j], sqq);
                sqk = fmaf(kv[j], kv[j], sqk);
                sqv = fmaf(vv[j], vv[j], sqv);
            }
        }
        sqh = warp_sum32(sqh);
        sqq = warp_sum32(sqq);
        sqk = warp_sum32(sqk);
        sqv = warp_sum32(sqv);
        if (lane == 0) {
            float invH = 1.0f / (float)H;
            inv_h[row] = __float2bfloat16(rsqrtf(sqh * invH + eps));
            inv_q[row] = __float2bfloat16(rsqrtf(sqq * invH + eps));
            inv_k[row] = __float2bfloat16(rsqrtf(sqk * invH + eps));
            inv_v[row] = __float2bfloat16(rsqrtf(sqv * invH + eps));
        }
    }

    // 1-pass single-write MsgGate + RMSNorm for chunk prefill (BM=16, H<=2560, dynamic SMEM ~92 KB on SM121a):
    // Eliminates the entire second HBM read+write pass (rms_scale_inplace_bf16_kernel = -75.5 MB/call)!
    __global__ void fused_lat_msg_mix_rms_1pass_kernel(
        const __nv_bfloat16* __restrict__ h_ptr,   // [M, H]
        const __nv_bfloat16* __restrict__ m_ptr,   // [M, H]
        const __nv_bfloat16* __restrict__ lat,     // [M, 64]
        const __nv_bfloat16* __restrict__ fg_w,    // [2*H, 64]
        const void* __restrict__ nw_ptr,           // [H] bf16 or f32
        bool nw_f32,
        __nv_bfloat16* __restrict__ out_bf16,      // [M, H]
        int M, int H, float eps
    ) {
        int m0 = blockIdx.x * 16;
        int tid = threadIdx.x;  // 0..127 (4 warps = 1M x 4N, each warp owns 16 rows x 16 cols/step)
        int warp = tid >> 5;
        int lane = tid & 31;
        int wn = warp;          // 0..3 (16 cols = 2 x 8 each)
        int group = lane >> 2;
        int t4 = lane & 3;

        extern __shared__ uint8_t dyn_smem[];
        __nv_bfloat16 (*sh_lat)[64] = reinterpret_cast<__nv_bfloat16 (*)[64]>(dyn_smem);           // 2,048 B
        __nv_bfloat16 (*sh_wf)[64]  = reinterpret_cast<__nv_bfloat16 (*)[64]>(dyn_smem + 2048);    // 8,192 B
        __nv_bfloat16 (*sh_wg)[64]  = reinterpret_cast<__nv_bfloat16 (*)[64]>(dyn_smem + 10240);   // 8,192 B
        float (*sh_sq)[4]           = reinterpret_cast<float (*)[4]>(dyn_smem + 18432);            //   256 B
        __nv_bfloat16* sh_out       = reinterpret_cast<__nv_bfloat16*>(dyn_smem + 18688);          // 16 * H * 2 B (73,728 B at H=2304 -> 92,416 B tot)

        // Load lat[m0..m0+15, 0..63] once (128 threads x 8 bf16 = 1024 bf16 = 16x64 exact!)
        {
            int r = tid >> 3;
            int c = (tid & 7) << 3;
            int cs = c ^ ((r & 7) << 3);
            bool om = (m0 + r) < M;
            cp_async_16_z(&sh_lat[r][cs], lat + (size_t)(om ? (m0 + r) : m0) * 64 + c, om);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
        }

        // Load lat[16, 64] permanently into warp registers via ldmatrix_x4 (4 ks steps)!
        uint32_t lat_reg[4][4];
        {
            int lr = lane & 15;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int lc = ks * 16 + ((lane >> 4) << 3);
                int lcs = lc ^ ((lr & 7) << 3);
                ldmatrix_x4(lat_reg[ks][0], lat_reg[ks][1], lat_reg[ks][2], lat_reg[ks][3],
                            static_cast<uint32_t>(__cvta_generic_to_shared(&sh_lat[lr][lcs])));
            }
        }

        int r0 = group;
        int r1 = r0 + 8;
        float sq0 = 0.0f, sq1 = 0.0f;

        for (int h0 = 0; h0 < H; h0 += 64) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int idx = tid + it * 128;
                int r = idx >> 3;
                int c = (idx & 7) << 3;
                int cs = c ^ ((r & 7) << 3);
                int hh = h0 + r;
                bool ok = (hh < H);
                cp_async_16_z(&sh_wf[r][cs], fg_w + (size_t)(ok ? hh : 0) * 64 + c, ok);
                cp_async_16_z(&sh_wg[r][cs], fg_w + (size_t)(ok ? (H + hh) : 0) * 64 + c, ok);
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            float f[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            float g[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            int b_sub = lane & 7;
            int b_kh = (lane >> 3) & 1;
            int b_row = wn * 16 + ((lane >> 4) << 3) + b_sub;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_sw = (ks * 16 + (b_kh << 3)) ^ (b_sub << 3);
                uint32_t bf0, bf1, bf2, bf3, bg0, bg1, bg2, bg3;
                ldmatrix_x4(bf0, bf1, bf2, bf3, static_cast<uint32_t>(__cvta_generic_to_shared(&sh_wf[b_row][c_sw])));
                ldmatrix_x4(bg0, bg1, bg2, bg3, static_cast<uint32_t>(__cvta_generic_to_shared(&sh_wg[b_row][c_sw])));
                mma_bf16_m16n8k16(f[0][0], f[0][1], f[0][2], f[0][3], lat_reg[ks][0], lat_reg[ks][1], lat_reg[ks][2], lat_reg[ks][3], bf0, bf1);
                mma_bf16_m16n8k16(f[1][0], f[1][1], f[1][2], f[1][3], lat_reg[ks][0], lat_reg[ks][1], lat_reg[ks][2], lat_reg[ks][3], bf2, bf3);
                mma_bf16_m16n8k16(g[0][0], g[0][1], g[0][2], g[0][3], lat_reg[ks][0], lat_reg[ks][1], lat_reg[ks][2], lat_reg[ks][3], bg0, bg1);
                mma_bf16_m16n8k16(g[1][0], g[1][1], g[1][2], g[1][3], lat_reg[ks][0], lat_reg[ks][1], lat_reg[ks][2], lat_reg[ks][3], bg2, bg3);
            }

            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int cl = h0 + wn * 16 + ni * 8 + t4 * 2;
                if (cl + 1 < H) {
                    if (m0 + r0 < M) {
                        size_t go0 = (size_t)(m0 + r0) * H + cl;
                        float2 hv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h_ptr + go0));
                        float2 mv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(m_ptr + go0));
                        float v0 = (1.0f - tanhf(f[ni][0])) * hv0.x + tanhf(g[ni][0]) * mv0.x;
                        float v1 = (1.0f - tanhf(f[ni][1])) * hv0.y + tanhf(g[ni][1]) * mv0.y;
                        sq0 = fmaf(v0, v0, fmaf(v1, v1, sq0));
                        *reinterpret_cast<__nv_bfloat162*>(sh_out + (size_t)r0 * H + cl) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                    if (m0 + r1 < M) {
                        size_t go1 = (size_t)(m0 + r1) * H + cl;
                        float2 hv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h_ptr + go1));
                        float2 mv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(m_ptr + go1));
                        float v2 = (1.0f - tanhf(f[ni][2])) * hv1.x + tanhf(g[ni][2]) * mv1.x;
                        float v3 = (1.0f - tanhf(f[ni][3])) * hv1.y + tanhf(g[ni][3]) * mv1.y;
                        sq1 = fmaf(v2, v2, fmaf(v3, v3, sq1));
                        *reinterpret_cast<__nv_bfloat162*>(sh_out + (size_t)r1 * H + cl) = __float22bfloat162_rn(make_float2(v2, v3));
                    }
                }
            }
            __syncthreads();
        }

        sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 1);
        sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 2);
        sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 1);
        sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 2);
        if (t4 == 0) {
            sh_sq[r0][wn] = sq0;
            sh_sq[r1][wn] = sq1;
        }
        __syncthreads();

        __shared__ float sh_inv[16];
        if (tid < 16) {
            float tot = sh_sq[tid][0] + sh_sq[tid][1] + sh_sq[tid][2] + sh_sq[tid][3];
            sh_inv[tid] = rsqrtf(tot / (float)H + eps);
        }
        __syncthreads();

        // Coalesced uint4 (8 bf16) normalized write-out directly from sh_out -> HBM (1 write total!)
        int n_vec = H >> 3;
        for (int r = 0; r < 16; ++r) {
            if (m0 + r >= M) break;
            float inv = sh_inv[r];
            const __nv_bfloat16* srow = sh_out + (size_t)r * H;
            __nv_bfloat16* drow = out_bf16 + (size_t)(m0 + r) * H;
            for (int v = tid; v < n_vec; v += 128) {
                int c = v << 3;
                uint4 u = *reinterpret_cast<const uint4*>(srow + c);
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
                __nv_bfloat162 ob[4];
                if (nw_f32) {
                    const float4* wf = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(nw_ptr) + c);
                    float4 w0 = wf[0], w1 = wf[1];
                    float2 a0 = __bfloat1622float2(p[0]), a1 = __bfloat1622float2(p[1]);
                    float2 a2 = __bfloat1622float2(p[2]), a3 = __bfloat1622float2(p[3]);
                    ob[0] = __float22bfloat162_rn(make_float2(a0.x * inv * w0.x, a0.y * inv * w0.y));
                    ob[1] = __float22bfloat162_rn(make_float2(a1.x * inv * w0.z, a1.y * inv * w0.w));
                    ob[2] = __float22bfloat162_rn(make_float2(a2.x * inv * w1.x, a2.y * inv * w1.y));
                    ob[3] = __float22bfloat162_rn(make_float2(a3.x * inv * w1.z, a3.y * inv * w1.w));
                } else {
                    uint4 wu = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(nw_ptr) + c);
                    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 a = __bfloat1622float2(p[j]);
                        float2 w = __bfloat1622float2(wp[j]);
                        ob[j] = __float22bfloat162_rn(make_float2(a.x * inv * w.x, a.y * inv * w.y));
                    }
                }
                *reinterpret_cast<uint4*>(drow + c) = *reinterpret_cast<const uint4*>(ob);
            }
        }
    }

    // Pass 1 of Fused MsgGate: BM=32, BH=64, 8 warps (2M x 4N), 28.5 KB SMEM -> 3 CTAs/SM (24 warps/SM)!
    // 100% coalesced 16B cp.async loads for lat, wf, wg, h, msg; ZERO [M, 2*H] fg DRAM tensor!
    __global__ void fused_lat_msg_mix_sq_mma_kernel(
        const __nv_bfloat16* __restrict__ h_ptr,   // [M, H]
        const __nv_bfloat16* __restrict__ m_ptr,   // [M, H]
        const __nv_bfloat16* __restrict__ lat,     // [M, 64]
        const __nv_bfloat16* __restrict__ fg_w,    // [2*H, 64]
        __nv_bfloat16* __restrict__ out_bf16,      // [M, H]
        float* __restrict__ inv_out,               // [M] (only written if need_inv)
        bool need_inv,
        int M, int H, float eps
    ) {
        int m0 = blockIdx.x * 32;
        int tid = threadIdx.x;  // 0..255 (8 warps = 2M x 4N)
        int warp = tid >> 5;
        int lane = tid & 31;
        int wm = warp >> 2;     // 0..1 (16 rows each)
        int wn = warp & 3;      // 0..3 (16 cols = 2 x 8 each)
        int group = lane >> 2;
        int t4 = lane & 3;

        __shared__ __align__(128) __nv_bfloat16 sh_lat[32][64];  // 4096 B
        __shared__ __align__(128) __nv_bfloat16 sh_wf[64][64];   // 8192 B
        __shared__ __align__(128) __nv_bfloat16 sh_wg[64][64];   // 8192 B
        __shared__ __align__(128) __nv_bfloat16 sh_h[32][64];    // 4096 B
        __shared__ __align__(128) __nv_bfloat16 sh_m[32][64];    // 4096 B
        __shared__ float sh_sq[32][4];                           // 512 B

        // Load lat[m0..m0+31, 0..63] once: 256 threads x 8 bf16 = 2048 bf16 in 1 cp.async!
        {
            int r = tid >> 3;
            int c = (tid & 7) << 3;
            int cs = c ^ ((r & 7) << 3);
            bool om = (m0 + r) < M;
            cp_async_16_z(&sh_lat[r][cs], lat + (size_t)(om ? (m0 + r) : m0) * 64 + c, om);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
        }

        int r0 = wm * 16 + group;
        int r1 = r0 + 8;
        float sq0 = 0.0f, sq1 = 0.0f;

        for (int h0 = 0; h0 < H; h0 += 64) {
            // Coalesced 16B cp.async for wf[64,64], wg[64,64], h[32,64], m[32,64]
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx = tid + it * 256;
                int r = idx >> 3;
                int c = (idx & 7) << 3;
                int cs = c ^ ((r & 7) << 3);
                int hh = h0 + r;
                bool ok = (hh < H);
                cp_async_16_z(&sh_wf[r][cs], fg_w + (size_t)(ok ? hh : 0) * 64 + c, ok);
                cp_async_16_z(&sh_wg[r][cs], fg_w + (size_t)(ok ? (H + hh) : 0) * 64 + c, ok);
            }
            {
                int r = tid >> 3;
                int c = (tid & 7) << 3;
                bool ok = ((m0 + r) < M) && ((h0 + c) < H);
                size_t goff = (size_t)(ok ? (m0 + r) : 0) * H + (ok ? (h0 + c) : 0);
                cp_async_16_z(&sh_h[r][c], h_ptr + goff, ok);
                cp_async_16_z(&sh_m[r][c], m_ptr + goff, ok);
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            float f[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            float g[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int kk0 = ks * 16;
                int kk1 = kk0 + 8;
                int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
                int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_lat[r0][o0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_lat[r1][o0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_lat[r0][o1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_lat[r1][o1]);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int c_row = wn * 16 + ni * 8 + group;
                    uint32_t bf0 = *reinterpret_cast<const uint32_t*>(&sh_wf[c_row][o0]);
                    uint32_t bf1 = *reinterpret_cast<const uint32_t*>(&sh_wf[c_row][o1]);
                    uint32_t bg0 = *reinterpret_cast<const uint32_t*>(&sh_wg[c_row][o0]);
                    uint32_t bg1 = *reinterpret_cast<const uint32_t*>(&sh_wg[c_row][o1]);
                    mma_bf16_m16n8k16(f[ni][0], f[ni][1], f[ni][2], f[ni][3], a0, a1, a2, a3, bf0, bf1);
                    mma_bf16_m16n8k16(g[ni][0], g[ni][1], g[ni][2], g[ni][3], a0, a1, a2, a3, bg0, bg1);
                }
            }

            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int cl = wn * 16 + ni * 8 + t4 * 2;
                if (h0 + cl + 1 < H) {
                    float2 hv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_h[r0][cl]));
                    float2 mv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_m[r0][cl]));
                    float v0 = (1.0f - tanhf(f[ni][0])) * hv0.x + tanhf(g[ni][0]) * mv0.x;
                    float v1 = (1.0f - tanhf(f[ni][1])) * hv0.y + tanhf(g[ni][1]) * mv0.y;
                    sq0 = fmaf(v0, v0, fmaf(v1, v1, sq0));
                    *reinterpret_cast<__nv_bfloat162*>(&sh_h[r0][cl]) = __float22bfloat162_rn(make_float2(v0, v1));

                    float2 hv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_h[r1][cl]));
                    float2 mv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_m[r1][cl]));
                    float v2 = (1.0f - tanhf(f[ni][2])) * hv1.x + tanhf(g[ni][2]) * mv1.x;
                    float v3 = (1.0f - tanhf(f[ni][3])) * hv1.y + tanhf(g[ni][3]) * mv1.y;
                    sq1 = fmaf(v2, v2, fmaf(v3, v3, sq1));
                    *reinterpret_cast<__nv_bfloat162*>(&sh_h[r1][cl]) = __float22bfloat162_rn(make_float2(v2, v3));
                }
            }
            __syncthreads();

            // Coalesced 16B uint4 store of sh_h[32][64] -> out_bf16
            {
                int r = tid >> 3;
                int c = (tid & 7) << 3;
                if ((m0 + r) < M && (h0 + c) < H) {
                    *reinterpret_cast<uint4*>(out_bf16 + (size_t)(m0 + r) * H + h0 + c) =
                        *reinterpret_cast<const uint4*>(&sh_h[r][c]);
                }
            }
            __syncthreads();
        }

        if (!need_inv) return;
        sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 1);
        sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 2);
        sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 1);
        sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 2);
        if (t4 == 0) {
            sh_sq[r0][wn] = sq0;
            sh_sq[r1][wn] = sq1;
        }
        __syncthreads();
        if (tid < 32 && (m0 + tid) < M) {
            float tot = sh_sq[tid][0] + sh_sq[tid][1] + sh_sq[tid][2] + sh_sq[tid][3];
            inv_out[m0 + tid] = rsqrtf(tot / (float)H + eps);
        }
    }

    // Pass 2 of Fused MsgGate: coalesced 16B in-place RMS scale (4 rows per 128-thread block)
    __global__ void rms_scale_inplace_bf16_kernel(
        __nv_bfloat16* __restrict__ x_bf16,
        const float* __restrict__ inv_ptr,
        const void* __restrict__ nw_ptr, bool nw_f32,
        int M, int H
    ) {
        int row = blockIdx.x * 4 + (threadIdx.x >> 5);
        int lane = threadIdx.x & 31;
        if (row >= M) return;
        float inv = inv_ptr[row];
        size_t roff = (size_t)row * H;
        for (int c = lane * 8; c < H; c += 32 * 8) {
            float rv[8], nw[8];
            load8(x_bf16, roff + c, false, rv);
            load8(nw_ptr, c, nw_f32, nw);
            __nv_bfloat162 ob[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                ob[j] = __float22bfloat162_rn(make_float2(rv[2 * j] * inv * nw[2 * j], rv[2 * j + 1] * inv * nw[2 * j + 1]));
            }
            *reinterpret_cast<uint4*>(x_bf16 + roff + c) = *reinterpret_cast<const uint4*>(ob);
        }
    }

    // Decode/Verify Fused MsgGate Pass 1 (`M <= 64`, `K == 64`, `grid = (cdiv(H, 64), B_G)`, `B_G in {1, 3}`)!
    // Fuses `lat = lh * inv_h + lm * inv_m`, `lat @ fg_w^T`, `(1 - tanh(f))*h + tanh(g)*m`, and deterministic partial_sq!
    template <int M_TILES>
    __global__ void fused_lat_msg_mix_sq_rows_kernel(
        const __nv_bfloat16* __restrict__ h_ptr,
        const __nv_bfloat16* __restrict__ m0,
        const __nv_bfloat16* __restrict__ m1,
        const __nv_bfloat16* __restrict__ m2,
        const __nv_bfloat16* __restrict__ lh_ptr, int lh_stride_m,
        const __nv_bfloat16* __restrict__ lm_ptr,
        const __nv_bfloat16* __restrict__ inv_h,
        const __nv_bfloat16* __restrict__ iq,
        const __nv_bfloat16* __restrict__ ik,
        const __nv_bfloat16* __restrict__ iv,
        const __nv_bfloat16* __restrict__ fg0,
        const __nv_bfloat16* __restrict__ fg1,
        const __nv_bfloat16* __restrict__ fg2,
        __nv_bfloat16* __restrict__ o0,
        __nv_bfloat16* __restrict__ o1,
        __nv_bfloat16* __restrict__ o2,
        float* __restrict__ partial_sq,
        bool need_inv,
        int M, int H, int n_hblk
    ) {
        int h0 = blockIdx.x * 64;
        int bg = blockIdx.y;
        int tid = threadIdx.x;  // 0..127 (4 warps)
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;
        int row0 = h0 + warp * 16;

        const __nv_bfloat16* m_p = (bg == 0) ? m0 : ((bg == 1) ? m1 : m2);
        const __nv_bfloat16* im_p = (bg == 0) ? iq : ((bg == 1) ? ik : iv);
        const __nv_bfloat16* fg_p = (bg == 0) ? fg0 : ((bg == 1) ? fg1 : fg2);
        __nv_bfloat16* out_p = (bg == 0) ? o0 : ((bg == 1) ? o1 : o2);

        __shared__ __align__(128) __nv_bfloat16 sh_lat[M_TILES * 16][64];
        __shared__ float sh_sq[M_TILES * 16][4];

        constexpr int X_TOT = M_TILES * 16 * 8;
        for (int idx = tid; idx < X_TOT; idx += 128) {
            int r = idx >> 3;
            int c = (idx & 7) << 3;
            int cs = c ^ ((r & 7) << 3);
            if (r < M) {
                float ih = __bfloat162float(inv_h[r]);
                float im = __bfloat162float(im_p[r]);
                float vlh[8], vlm[8];
                load8(lh_ptr, (size_t)r * lh_stride_m + (size_t)bg * 64 + c, false, vlh);
                load8(lm_ptr, ((size_t)bg * M + r) * 64 + c, false, vlm);
                __nv_bfloat162 ob[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ob[j] = __float22bfloat162_rn(make_float2(
                        vlh[2 * j] * ih + vlm[2 * j] * im,
                        vlh[2 * j + 1] * ih + vlm[2 * j + 1] * im
                    ));
                }
                *reinterpret_cast<uint4*>(&sh_lat[r][cs]) = *reinterpret_cast<const uint4*>(ob);
            } else {
                *reinterpret_cast<uint4*>(&sh_lat[r][cs]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float sq0[M_TILES], sq1[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) { sq0[mt] = 0.0f; sq1[mt] = 0.0f; }

        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int cr = row0 + ni * 8 + group;
            bool ok = (cr < H);
            const __nv_bfloat16* wf_r = fg_p + (size_t)(ok ? cr : 0) * 64;
            const __nv_bfloat16* wg_r = fg_p + (size_t)(ok ? (H + cr) : 0) * 64;
            uint4 ufa = ok ? ld_cs_u4(wf_r + t4 * 8) : make_uint4(0, 0, 0, 0);
            uint4 ufb = ok ? ld_cs_u4(wf_r + 32 + t4 * 8) : make_uint4(0, 0, 0, 0);
            uint4 uga = ok ? ld_cs_u4(wg_r + t4 * 8) : make_uint4(0, 0, 0, 0);
            uint4 ugb = ok ? ld_cs_u4(wg_r + 32 + t4 * 8) : make_uint4(0, 0, 0, 0);

            uint32_t bf0[4], bf1[4], bg0[4], bg1[4];
            unpack_b64_quad(ufa, lane, t4, bf0[0], bf0[1], bf0[2], bf0[3]);
            unpack_b64_quad(ufb, lane, t4, bf1[0], bf1[1], bf1[2], bf1[3]);
            unpack_b64_quad(uga, lane, t4, bg0[0], bg0[1], bg0[2], bg0[3]);
            unpack_b64_quad(ugb, lane, t4, bg1[0], bg1[1], bg1[2], bg1[3]);

            float f[M_TILES][4], g[M_TILES][4];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                f[mt][0] = f[mt][1] = f[mt][2] = f[mt][3] = 0.0f;
                g[mt][0] = g[mt][1] = g[mt][2] = g[mt][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int kk0 = ks * 16, kk1 = kk0 + 8;
                int o_s0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
                int o_s1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
                uint32_t fx = (ks < 2) ? bf0[ks * 2] : bf1[(ks - 2) * 2];
                uint32_t fy = (ks < 2) ? bf0[ks * 2 + 1] : bf1[(ks - 2) * 2 + 1];
                uint32_t gx = (ks < 2) ? bg0[ks * 2] : bg1[(ks - 2) * 2];
                uint32_t gy = (ks < 2) ? bg0[ks * 2 + 1] : bg1[(ks - 2) * 2 + 1];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int r0 = mt * 16 + group, r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_lat[r0][o_s0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_lat[r1][o_s0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_lat[r0][o_s1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_lat[r1][o_s1]);
                    mma_bf16_m16n8k16(f[mt][0], f[mt][1], f[mt][2], f[mt][3], a0, a1, a2, a3, fx, fy);
                    mma_bf16_m16n8k16(g[mt][0], g[mt][1], g[mt][2], g[mt][3], a0, a1, a2, a3, gx, gy);
                }
            }
            int col = row0 + ni * 8 + t4 * 2;
            if (col + 1 < H) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int r0 = mt * 16 + group, r1 = r0 + 8;
                    if (r0 < M) {
                        size_t off0 = (size_t)r0 * H + col;
                        float2 hv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h_ptr + off0));
                        float2 mv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(m_p + off0));
                        float v0 = (1.0f - tanhf(f[mt][0])) * hv.x + tanhf(g[mt][0]) * mv.x;
                        float v1 = (1.0f - tanhf(f[mt][1])) * hv.y + tanhf(g[mt][1]) * mv.y;
                        sq0[mt] = fmaf(v0, v0, fmaf(v1, v1, sq0[mt]));
                        *reinterpret_cast<__nv_bfloat162*>(out_p + off0) = __float22bfloat162_rn(make_float2(v0, v1));
                    }
                    if (r1 < M) {
                        size_t off1 = (size_t)r1 * H + col;
                        float2 hv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h_ptr + off1));
                        float2 mv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(m_p + off1));
                        float v2 = (1.0f - tanhf(f[mt][2])) * hv.x + tanhf(g[mt][2]) * mv.x;
                        float v3 = (1.0f - tanhf(f[mt][3])) * hv.y + tanhf(g[mt][3]) * mv.y;
                        sq1[mt] = fmaf(v2, v2, fmaf(v3, v3, sq1[mt]));
                        *reinterpret_cast<__nv_bfloat162*>(out_p + off1) = __float22bfloat162_rn(make_float2(v2, v3));
                    }
                }
            }
        }

        if (!need_inv) return;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float s0 = sq0[mt];
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
            float s1 = sq1[mt];
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
            if (t4 == 0) {
                sh_sq[mt * 16 + group][warp] = s0;
                sh_sq[mt * 16 + group + 8][warp] = s1;
            }
        }
        __syncthreads();
        if (tid < M) {
            float tot = sh_sq[tid][0] + sh_sq[tid][1] + sh_sq[tid][2] + sh_sq[tid][3];
            partial_sq[((size_t)bg * M + tid) * n_hblk + blockIdx.x] = tot;
        }
    }

    // Decode/Verify Fused MsgGate Pass 2: deterministic fixed-order sum of partial_sq + vectorized 16B RMS scale!
    __global__ void rms_scale_from_partial_bf16_kernel(
        __nv_bfloat16* __restrict__ o0,
        __nv_bfloat16* __restrict__ o1,
        __nv_bfloat16* __restrict__ o2,
        const float* __restrict__ partial_sq,
        const void* __restrict__ nw0, bool nw0_f32,
        const void* __restrict__ nw1, bool nw1_f32,
        const void* __restrict__ nw2, bool nw2_f32,
        int M, int H, int n_hblk, float eps
    ) {
        int bg = blockIdx.y;
        int row = blockIdx.x * 4 + (threadIdx.x >> 5);
        int lane = threadIdx.x & 31;
        if (row >= M) return;
        __nv_bfloat16* x_bf16 = (bg == 0) ? o0 : ((bg == 1) ? o1 : o2);
        const void* nw_ptr = (bg == 0) ? nw0 : ((bg == 1) ? nw1 : nw2);
        if (!nw_ptr) return;
        bool nw_f32 = (bg == 0) ? nw0_f32 : ((bg == 1) ? nw1_f32 : nw2_f32);
        const float* prow = partial_sq + ((size_t)bg * M + row) * n_hblk;
        float inv = 0.0f;
        if (lane == 0) {
            float tot = 0.0f;
            for (int b = 0; b < n_hblk; ++b) tot += prow[b];
            inv = rsqrtf(tot / (float)H + eps);
        }
        inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
        size_t roff = (size_t)row * H;
        for (int c = lane * 8; c < H; c += 32 * 8) {
            float rv[8], nw[8];
            load8(x_bf16, roff + c, false, rv);
            load8(nw_ptr, c, nw_f32, nw);
            __nv_bfloat162 ob[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                ob[j] = __float22bfloat162_rn(make_float2(rv[2 * j] * inv * nw[2 * j], rv[2 * j + 1] * inv * nw[2 * j + 1]));
            }
            *reinterpret_cast<uint4*>(x_bf16 + roff + c) = *reinterpret_cast<const uint4*>(ob);
        }
    }

    // 1-launch fused Q (D=128) + Rel (d_rel=16) scale + L2Clip + optional global log_scale (zero copies on strided slices!)
    __global__ void qk_clip_log_pair_kernel(
        const __nv_bfloat16* __restrict__ q_in, int64_t s_qm, int64_t s_qh,
        const void* __restrict__ q_scale, bool q_sc_f32,
        const __nv_bfloat16* __restrict__ r_in, int64_t s_rm, int64_t s_rh,
        const void* __restrict__ r_scale, bool r_sc_f32,
        const void* __restrict__ pos_ptr, bool has_pos, bool pos_i64,
        __nv_bfloat16* __restrict__ q_out,
        __nv_bfloat16* __restrict__ r_out,
        int Hq, float q_thr, float r_thr, float log_alpha, float inv_floor
    ) {
        int m = blockIdx.x;
        int h = blockIdx.y;
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;

        float log_mult = 1.0f;
        if (has_pos) {
            float p = pos_i64 ? (float)(reinterpret_cast<const int64_t*>(pos_ptr)[m])
                              : (float)(reinterpret_cast<const int32_t*>(pos_ptr)[m]);
            float ratio = fmaxf((p + 1.0f) * inv_floor, 1.0f);
            log_mult = 1.0f + log_alpha * logf(ratio);
        }

        if (warp == 0) {
            int c = lane * 4;
            uint2 qv_u = *reinterpret_cast<const uint2*>(q_in + (size_t)m * s_qm + (size_t)h * s_qh + c);
            const __nv_bfloat162* qv_b = reinterpret_cast<const __nv_bfloat162*>(&qv_u);
            float2 q01 = __bfloat1622float2(qv_b[0]);
            float2 q23 = __bfloat1622float2(qv_b[1]);
            float s0, s1, s2, s3;
            size_t soff = (size_t)h * 128 + c;
            if (q_sc_f32) {
                float4 sf = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(q_scale) + soff);
                s0 = sf.x; s1 = sf.y; s2 = sf.z; s3 = sf.w;
            } else {
                uint2 su = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(q_scale) + soff);
                const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
                float2 sf0 = __bfloat1622float2(sb[0]);
                float2 sf1 = __bfloat1622float2(sb[1]);
                s0 = sf0.x; s1 = sf0.y; s2 = sf1.x; s3 = sf1.y;
            }
            float v0 = q01.x * s0, v1 = q01.y * s1, v2 = q23.x * s2, v3 = q23.y * s3;
            float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
            sq = warp_sum32(sq);
            float mult = fminf(q_thr / (sqrtf(sq) + 1e-6f), 1.0f) * log_mult;
            __nv_bfloat162 ob[2];
            ob[0] = __float22bfloat162_rn(make_float2(v0 * mult, v1 * mult));
            ob[1] = __float22bfloat162_rn(make_float2(v2 * mult, v3 * mult));
            *reinterpret_cast<uint2*>(q_out + ((size_t)m * Hq + h) * 128 + c) = *reinterpret_cast<const uint2*>(ob);
        } else if (lane < 16) {
            float rv = __bfloat162float(r_in[(size_t)m * s_rm + (size_t)h * s_rh + lane]);
            size_t soff = (size_t)h * 16 + lane;
            float sc = r_sc_f32 ? reinterpret_cast<const float*>(r_scale)[soff]
                                : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(r_scale)[soff]);
            float v = rv * sc;
            float sq = v * v;
            sq += __shfl_xor_sync(0x0000FFFFu, sq, 8);
            sq += __shfl_xor_sync(0x0000FFFFu, sq, 4);
            sq += __shfl_xor_sync(0x0000FFFFu, sq, 2);
            sq += __shfl_xor_sync(0x0000FFFFu, sq, 1);
            float mult = fminf(r_thr / (sqrtf(sq) + 1e-6f), 1.0f) * log_mult;
            r_out[((size_t)m * Hq + h) * 16 + lane] = __float2bfloat16(v * mult);
        }
    }

    // =========================================================================
    // 7. SM121a Fused On-The-Fly RelPosBias + Dynamic Sink FlashAttention2 (BM=64, BN=64, D=128, D_REL=16)
    //    v22: ldmatrix.x4 / ldmatrix.x4.trans for K/V/RP, overlapped K_next+RP_next cp.async behind Softmax+P@V,
    //    optional prefix (O_pre, LSE_pre) exact base-2 LSE merge, and optional fused strided sigmoid(GATE) epilogue!
    // =========================================================================
    __global__ void rel_sink_attn_chunk_sm121_kernel(
        const __nv_bfloat16* __restrict__ Q,    // [M, Hq, 128]
        const __nv_bfloat16* __restrict__ K,    // [Hk, kv_len, 128]
        const __nv_bfloat16* __restrict__ V,    // [Hk, kv_len, 128]
        const __nv_bfloat16* __restrict__ RH,   // [M, Hq, 16]
        const __nv_bfloat16* __restrict__ RP,   // [Hq, 16, rel_extent] or [16, rel_extent]
        const __nv_bfloat16* __restrict__ SNK,  // [M, Hq]
        const int32_t* __restrict__ POS,        // [M]
        const __nv_bfloat16* __restrict__ OPRE, // optional [M, Hq, 128]
        const float* __restrict__ LSEP,         // optional [M, Hq] (base-2 LSE)
        const __nv_bfloat16* __restrict__ GATE, // optional [M, Hq * 128] (strided s_gm)
        uint32_t* __restrict__ AMAX_OUT,        // optional [1] pre-zeroed uint32 amax bits
        __nv_bfloat16* __restrict__ OUT,        // [M, Hq * 128]
        int64_t s_qm, int64_t s_qh,
        int64_t s_kh, int64_t s_kr,
        int64_t s_vh, int64_t s_vr,
        int64_t s_rhm, int64_t s_rhh,
        int64_t s_rph, int64_t s_rpr,
        int64_t s_sm, int64_t s_sh,
        int64_t s_opm, int64_t s_oph,
        int64_t s_lsm, int64_t s_lsh,
        int64_t s_gm,
        int M, int kv_len, int kv_start,
        int Hq, int rep, int window, int rel_extent, float scale_l2
    ) {
        int m0 = blockIdx.x * 64;
        int h = blockIdx.y;
        int hk = h / rep;
        int tid = threadIdx.x;  // 0..127 (4 warps, 16 Q rows per warp)
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;

        // 39,424 B total SMEM (< 48 KB -> guaranteed 2 CTAs/SM, 0 bank conflicts on K/V!)
        __shared__ __align__(128) uint8_t smKB_raw[18432];       // smK[64][128] (16,384 B) / smBias[64][144] (18,432 B)
        __shared__ __align__(128) __nv_bfloat16 smV[64][128];    // 16,384 B
        __shared__ __align__(128) __nv_bfloat16 smRP[16][144];   //  4,608 B (also stages RH[64][16] at init!)
        __nv_bfloat16 (*smK)[128]    = reinterpret_cast<__nv_bfloat16 (*)[128]>(smKB_raw);
        __nv_bfloat16 (*smBias)[144] = reinterpret_cast<__nv_bfloat16 (*)[144]>(smKB_raw);

        constexpr float LOG2E = 1.4426950408889634f;

        // 1. Load Q[m0..m0+63, 0..127] into smK & RH[m0..m0+63, 0..15] into smRP -> keep permanently in registers!
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int idx = tid + it * 128;
            int r = idx >> 4;
            int c = (idx & 15) << 3;
            int cs = c ^ ((r & 7) << 3);
            bool om = (m0 + r) < M;
            cp_async_16_z(&smK[r][cs], Q + (size_t)(om ? (m0 + r) : 0) * s_qm + (size_t)h * s_qh + c, om);
        }
        {
            __nv_bfloat16 (*smRH)[16] = reinterpret_cast<__nv_bfloat16 (*)[16]>(smRP);
            int r = tid >> 1;
            int c = (tid & 1) << 3;
            bool om = (m0 + r) < M;
            cp_async_16_z(&smRH[r][c], RH + (size_t)(om ? (m0 + r) : 0) * s_rhm + (size_t)h * s_rhh + c, om);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        uint32_t q_reg[8][4];
        int r0 = warp * 16 + group;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int qr = warp * 16 + (lane & 15);
            int qk = ks * 16 + ((lane >> 4) << 3);
            int qcs = qk ^ ((qr & 7) << 3);
            uint32_t qaddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[qr][qcs]));
            ldmatrix_x4(q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], qaddr);
        }
        // Premultiply RH by LOG2E once in registers so smBias is already in base-2 log scale!
        uint32_t rh_reg[4];
        {
            const __nv_bfloat16 (*smRH)[16] = reinterpret_cast<const __nv_bfloat16 (*)[16]>(smRP);
            auto scale_b2 = [](const __nv_bfloat16* ptr) -> uint32_t {
                float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ptr));
                __nv_bfloat162 b = __float22bfloat162_rn(make_float2(f.x * LOG2E, f.y * LOG2E));
                return *reinterpret_cast<const uint32_t*>(&b);
            };
            rh_reg[0] = scale_b2(&smRH[r0][t4 * 2]);
            rh_reg[1] = scale_b2(&smRH[r1][t4 * 2]);
            rh_reg[2] = scale_b2(&smRH[r0][8 + t4 * 2]);
            rh_reg[3] = scale_b2(&smRH[r1][8 + t4 * 2]);
        }
        __syncthreads();

        int mr0 = m0 + r0;
        int mr1 = m0 + r1;
        int qp0 = (mr0 < M) ? POS[mr0] : -1;
        int qp1 = (mr1 < M) ? POS[mr1] : -1;
        int min_qp = POS[m0];
        int max_qp = POS[(m0 + 63 < M) ? (m0 + 63) : (M - 1)];

        int j_hi = max_qp - kv_start + 1;
        if (j_hi > kv_len) j_hi = kv_len;
        int j_lo = 0;
        if (window > 0) {
            j_lo = min_qp - kv_start - window + 1;
            if (j_lo < 0) j_lo = 0;
        }

        float m_i0 = -1e38f, m_i1 = -1e38f;
        float l_i0 = 0.0f, l_i1 = 0.0f;
        float acc[16][4];
        #pragma unroll
        for (int di = 0; di < 16; ++di)
            for (int t = 0; t < 4; ++t) acc[di][t] = 0.0f;

        const __nv_bfloat16* k_h = K + (size_t)hk * s_kh;
        const __nv_bfloat16* v_h = V + (size_t)hk * s_vh;
        const __nv_bfloat16* rp_h = RP + (size_t)h * s_rph;

        auto issue_k_rp = [&](int j_tile) {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int idx = tid + it * 128;
                int r = idx >> 4;
                int c = (idx & 15) << 3;
                int cs = c ^ ((r & 7) << 3);
                bool ok = (j_tile + r) < j_hi;
                cp_async_16_z(&smK[r][cs], k_h + (size_t)(ok ? (j_tile + r) : 0) * s_kr + c, ok);
            }
            int d_lo_t = min_qp - (kv_start + j_tile + 63);
            int d_hi_t = max_qp - (kv_start + j_tile);
            if ((d_hi_t >= 0) && (d_lo_t < rel_extent)) {
                int d_base = d_lo_t & ~7;
                // 16 rows x 18 blocks of 8 bf16 = 288 uint4 loads across 128 threads (2-3 cp.async/thread!)
                #pragma unroll
                for (int it = 0; it < 3; ++it) {
                    int idx = tid + it * 128;
                    if (idx < 288) {
                        int rr = idx / 18;
                        int cb = idx - rr * 18;
                        int d = d_base + (cb << 3);
                        bool ok8 = (d >= 0) && (d + 8 <= rel_extent);
                        cp_async_16_z(&smRP[rr][cb << 3], rp_h + (size_t)rr * s_rpr + (ok8 ? d : 0), ok8);
                    }
                }
            }
            cp_async_commit();
        };

        if (j_lo < j_hi) {
            issue_k_rp(j_lo);
        }

        for (int j0 = j_lo; j0 < j_hi; j0 += 64) {
            int d_lo = min_qp - (kv_start + j0 + 63);
            int d_hi = max_qp - (kv_start + j0);
            bool has_rel = (d_hi >= 0) && (d_lo < rel_extent);
            int d_base = d_lo & ~7;
            bool has_next = (j0 + 64 < j_hi);

            // Wait for K(j0) + RP(j0) (committed before previous P@V finished, or before loop)
            cp_async_wait<0>();
            __syncthreads();

            // Overlap V(j0) cp.async DMA with Q@K^T + RelBias + Softmax!
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int idx = tid + it * 128;
                int r = idx >> 4;
                int c = (idx & 15) << 3;
                int cs = c ^ ((r & 7) << 3);
                bool ok = (j0 + r) < j_hi;
                cp_async_16_z(&smV[r][cs], v_h + (size_t)(ok ? (j0 + r) : 0) * s_vr + c, ok);
            }
            cp_async_commit();

            // Compute scores[8][4] = Q @ smK^T * scale_l2 using ldmatrix.x4!
            float sc[8][4];
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni)
                for (int t = 0; t < 4; ++t) sc[ni][t] = 0.0f;

            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int k_half = (lane >> 3) & 1;
                int kr_sub = lane & 7;
                int c_sw = (ks * 16 + k_half * 8) ^ (kr_sub << 3);
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    int n_blk = (np << 1) + (lane >> 4);
                    int kr = (n_blk << 3) + kr_sub;
                    uint32_t kb0, kb1, kb2, kb3;
                    uint32_t kaddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[kr][c_sw]));
                    ldmatrix_x4(kb0, kb1, kb2, kb3, kaddr);
                    mma_bf16_m16n8k16(sc[np * 2][0], sc[np * 2][1], sc[np * 2][2], sc[np * 2][3],
                                      q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], kb0, kb1);
                    mma_bf16_m16n8k16(sc[np * 2 + 1][0], sc[np * 2 + 1][1], sc[np * 2 + 1][2], sc[np * 2 + 1][3],
                                      q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], kb2, kb3);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni)
                for (int t = 0; t < 4; ++t) sc[ni][t] *= scale_l2;

            // Reuse smKB_raw as smBias[64][144] once all warps finish Q@K^T!
            if (has_rel) {
                __syncthreads();
                int rp_row = lane & 15;
                #pragma unroll
                for (int dp = 0; dp < 9; ++dp) {
                    int d_blk = (dp << 1) + (lane >> 4);
                    uint32_t rb0, rb1, rb2, rb3;
                    uint32_t raddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smRP[rp_row][d_blk << 3]));
                    ldmatrix_x4_trans(rb0, rb1, rb2, rb3, raddr);
                    float bv0 = 0.f, bv1 = 0.f, bv2 = 0.f, bv3 = 0.f;
                    float bv4 = 0.f, bv5 = 0.f, bv6 = 0.f, bv7 = 0.f;
                    mma_bf16_m16n8k16(bv0, bv1, bv2, bv3, rh_reg[0], rh_reg[1], rh_reg[2], rh_reg[3], rb0, rb1);
                    mma_bf16_m16n8k16(bv4, bv5, bv6, bv7, rh_reg[0], rh_reg[1], rh_reg[2], rh_reg[3], rb2, rb3);
                    int dc0 = (dp * 2) * 8 + t4 * 2;
                    int dc1 = dc0 + 8;
                    *reinterpret_cast<__nv_bfloat162*>(&smBias[r0][dc0]) = __float22bfloat162_rn(make_float2(bv0, bv1));
                    *reinterpret_cast<__nv_bfloat162*>(&smBias[r1][dc0]) = __float22bfloat162_rn(make_float2(bv2, bv3));
                    *reinterpret_cast<__nv_bfloat162*>(&smBias[r0][dc1]) = __float22bfloat162_rn(make_float2(bv4, bv5));
                    *reinterpret_cast<__nv_bfloat162*>(&smBias[r1][dc1]) = __float22bfloat162_rn(make_float2(bv6, bv7));
                }
                __syncwarp();
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    int c0 = ni * 8 + t4 * 2;
                    int kvp0 = kv_start + j0 + c0;
                    int kvp1 = kvp0 + 1;
                    int d00 = qp0 - kvp0, d01 = qp0 - kvp1;
                    int d10 = qp1 - kvp0, d11 = qp1 - kvp1;
                    int b00 = d00 - d_base, b01 = d01 - d_base;
                    int b10 = d10 - d_base, b11 = d11 - d_base;
                    if (mr0 < M && d00 >= 0 && d00 < rel_extent && (unsigned)b00 < 144u) sc[ni][0] += __bfloat162float(smBias[r0][b00]);
                    if (mr0 < M && d01 >= 0 && d01 < rel_extent && (unsigned)b01 < 144u) sc[ni][1] += __bfloat162float(smBias[r0][b01]);
                    if (mr1 < M && d10 >= 0 && d10 < rel_extent && (unsigned)b10 < 144u) sc[ni][2] += __bfloat162float(smBias[r1][b10]);
                    if (mr1 < M && d11 >= 0 && d11 < rel_extent && (unsigned)b11 < 144u) sc[ni][3] += __bfloat162float(smBias[r1][b11]);
                }
            }

            // smK/smBias/smRP are now free! Prefetch K(j0+64) + RP(j0+64) behind Softmax + P@V!
            if (has_next) {
                __syncthreads();
                issue_k_rp(j0 + 64);
            }

            // Mask causal/window + row-max online softmax (overlapped with V(j0) and K(j0+64)!)
            float mt0 = -1e38f, mt1 = -1e38f;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int c0 = ni * 8 + t4 * 2;
                int c1 = c0 + 1;
                int kvp0 = kv_start + j0 + c0;
                int kvp1 = kvp0 + 1;
                int d00 = qp0 - kvp0, d01 = qp0 - kvp1;
                int d10 = qp1 - kvp0, d11 = qp1 - kvp1;
                bool ok00 = (mr0 < M) && (j0 + c0 < j_hi) && (d00 >= 0) && (window == 0 || d00 < window);
                bool ok01 = (mr0 < M) && (j0 + c1 < j_hi) && (d01 >= 0) && (window == 0 || d01 < window);
                bool ok10 = (mr1 < M) && (j0 + c0 < j_hi) && (d10 >= 0) && (window == 0 || d10 < window);
                bool ok11 = (mr1 < M) && (j0 + c1 < j_hi) && (d11 >= 0) && (window == 0 || d11 < window);
                sc[ni][0] = ok00 ? sc[ni][0] : -1e38f;
                sc[ni][1] = ok01 ? sc[ni][1] : -1e38f;
                sc[ni][2] = ok10 ? sc[ni][2] : -1e38f;
                sc[ni][3] = ok11 ? sc[ni][3] : -1e38f;
                mt0 = fmaxf(mt0, fmaxf(sc[ni][0], sc[ni][1]));
                mt1 = fmaxf(mt1, fmaxf(sc[ni][2], sc[ni][3]));
            }
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

            float mn0 = fmaxf(m_i0, mt0);
            float mn1 = fmaxf(m_i1, mt1);
            float sm0 = (mn0 > -1e30f) ? mn0 : 0.0f;
            float sm1 = (mn1 > -1e30f) ? mn1 : 0.0f;
            float a0 = (m_i0 > -1e30f) ? exp2f(m_i0 - sm0) : 0.0f;
            float a1 = (m_i1 > -1e30f) ? exp2f(m_i1 - sm1) : 0.0f;

            float ls0 = 0.0f, ls1 = 0.0f;
            uint32_t p_reg[4][4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int n0 = ks * 2;
                int n1 = n0 + 1;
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
            m_i0 = (mn0 > -1e30f) ? mn0 : -1e38f;
            m_i1 = (mn1 > -1e30f) ? mn1 : -1e38f;

            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                acc[di][0] *= a0; acc[di][1] *= a0;
                acc[di][2] *= a1; acc[di][3] *= a1;
            }

            // Wait for V(j0) ONLY (leaving K(j0+64)+RP(j0+64) streaming in flight during P@V!)
            if (has_next) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            // Hardware ldmatrix.x4.trans P @ smV Tensor Core MMA!
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int k_row = ks * 16 + (lane & 15);
                int sw_k = k_row & 7;
                #pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    int d_blk = (dp << 1) + (lane >> 4);
                    int c_sw = (d_blk ^ sw_k) << 3;
                    uint32_t vb0, vb1, vb2, vb3;
                    uint32_t vaddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smV[k_row][c_sw]));
                    ldmatrix_x4_trans(vb0, vb1, vb2, vb3, vaddr);
                    int d0 = dp * 2;
                    int d1 = d0 + 1;
                    mma_bf16_m16n8k16(acc[d0][0], acc[d0][1], acc[d0][2], acc[d0][3],
                                      p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], vb0, vb1);
                    mma_bf16_m16n8k16(acc[d1][0], acc[d1][1], acc[d1][2], acc[d1][3],
                                      p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], vb2, vb3);
                }
            }
        }

        // Dynamic sink + optional exact prefix (O_pre, LSE_pre) merge + optional fused strided sigmoid(GATE) + optional amax!
        float w_amax = 0.0f;
        auto finish_row = [&](int mr, float m_i, float l_i, int idx_lo) {
            if (mr >= M) return;
            float snk = __bfloat162float(SNK[(size_t)mr * s_sm + (size_t)h * s_sh]) * LOG2E;
            float lse_p = (LSEP != nullptr) ? LSEP[(size_t)mr * s_lsm + (size_t)h * s_lsh] : -1e38f;
            float m_tot = fmaxf(fmaxf(m_i, snk), lse_p);
            float w_tail = (m_i > -1e30f) ? exp2f(m_i - m_tot) : 0.0f;
            float w_pre = (LSEP != nullptr && lse_p > -1e30f) ? exp2f(lse_p - m_tot) : 0.0f;
            float l_tot = l_i * w_tail + w_pre + exp2f(snk - m_tot);
            float inv_l = 1.0f / l_tot;
            float s_tail = w_tail * inv_l;
            float s_pre = w_pre * inv_l;
            const __nv_bfloat16* op_row = (OPRE != nullptr) ? (OPRE + (size_t)mr * s_opm + (size_t)h * s_oph) : nullptr;
            const __nv_bfloat16* g_row  = (GATE != nullptr) ? (GATE + (size_t)mr * s_gm + h * 128) : nullptr;
            __nv_bfloat16* orow = OUT + (size_t)mr * (Hq * 128) + h * 128;
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                int c = di * 8 + t4 * 2;
                float v0 = acc[di][idx_lo] * s_tail;
                float v1 = acc[di][idx_lo + 1] * s_tail;
                if (op_row != nullptr) {
                    float2 op2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(op_row + c));
                    v0 = fmaf(op2.x, s_pre, v0);
                    v1 = fmaf(op2.y, s_pre, v1);
                }
                if (g_row != nullptr) {
                    float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row + c));
                    v0 *= 1.0f / (1.0f + __expf(-g2.x));
                    v1 *= 1.0f / (1.0f + __expf(-g2.y));
                }
                if (AMAX_OUT != nullptr) {
                    w_amax = fmaxf(w_amax, fmaxf(fabsf(v0), fabsf(v1)));
                }
                *reinterpret_cast<__nv_bfloat162*>(orow + c) = __float22bfloat162_rn(make_float2(v0, v1));
            }
        };
        finish_row(mr0, m_i0, l_i0, 0);
        finish_row(mr1, m_i1, l_i1, 2);
        if (AMAX_OUT != nullptr) {
            w_amax = warp_max32(w_amax);
            if (lane == 0 && w_amax > 0.0f) {
                atomicMax(AMAX_OUT, __float_as_uint(w_amax));
            }
        }
    }

    // =========================================================================
    // 7b. Zero-Copy Fused Prefill Chunk Kernels (SConv + KV Norm + KV Write + NVFP4 Scale)
    // =========================================================================

    __global__ void copy_swa_ring_past_kernel(
        const __nv_bfloat16* __restrict__ k_ring, // [Hk, W, 128]
        const __nv_bfloat16* __restrict__ v_ring, // [Hk, W, 128]
        __nv_bfloat16* __restrict__ k_vis,        // [Hk, n_past + M, 128]
        __nv_bfloat16* __restrict__ v_vis,        // [Hk, n_past + M, 128]
        int64_t s_krh, int64_t s_vrh, int64_t s_kvh, int64_t s_vvh,
        int past_lo, int n_past, int W
    ) {
        int r = blockIdx.x;
        int hk = blockIdx.y;
        int tid = threadIdx.x; // 0..31 -> 0..15 for K, 16..31 for V (16 * 8 bf16 = 128!)
        int is_v = tid >> 4;
        int c = (tid & 15) << 3;
        int slot = (past_lo + r) % W;
        if (!is_v) {
            *reinterpret_cast<uint4*>(k_vis + (size_t)hk * s_kvh + (size_t)r * 128 + c) =
                *reinterpret_cast<const uint4*>(k_ring + (size_t)hk * s_krh + (size_t)slot * 128 + c);
        } else {
            *reinterpret_cast<uint4*>(v_vis + (size_t)hk * s_vvh + (size_t)r * 128 + c) =
                *reinterpret_cast<const uint4*>(v_ring + (size_t)hk * s_vrh + (size_t)slot * 128 + c);
        }
    }

    // 1-launch fused chunk SWA K+V sconv_static(taps=4) + L2-clip(K) + RMSNorm(V) + write k_vis/v_vis + ring update!
    // Reads directly from strided packed QKV views (ZERO .contiguous() copies!).
    __global__ void sconv_static_kv_norm_chunk_kernel(
        const __nv_bfloat16* __restrict__ xk, int64_t s_xk,
        const __nv_bfloat16* __restrict__ xv, int64_t s_xv,
        const __nv_bfloat16* __restrict__ wk,  // [Hk*128, 4]
        const __nv_bfloat16* __restrict__ wv,  // [Hk*128, 4]
        const float* __restrict__ ks_sec,      // [3, Hk*128]
        const float* __restrict__ vs_sec,      // [3, Hk*128]
        __nv_bfloat16* __restrict__ k_vis, int64_t s_kvh,
        __nv_bfloat16* __restrict__ v_vis, int64_t s_vvh,
        __nv_bfloat16* __restrict__ k_ring, int64_t s_krh,
        __nv_bfloat16* __restrict__ v_ring, int64_t s_vrh,
        int M, int Hk, int L, int n_past, int W,
        float inv_scale, float qk_clip, float eps
    ) {
        int m = blockIdx.x;
        int hk = blockIdx.y;
        int warp = threadIdx.x >> 5;  // 0 = K, 1 = V
        int lane = threadIdx.x & 31;  // 4 elements per lane -> 128 elements/head
        int ch0 = hk * 128 + lane * 4;
        int Ck = Hk * 128;

        const __nv_bfloat16* x_ptr = (warp == 0) ? xk : xv;
        int64_t s_x = (warp == 0) ? s_xk : s_xv;
        const __nv_bfloat16* w_ptr = (warp == 0) ? wk : wv;
        const float* sec_ptr = (warp == 0) ? ks_sec : vs_sec;

        auto load4 = [&](int row, float out4[4]) {
            if (row >= 0) {
                uint2 u = *reinterpret_cast<const uint2*>(x_ptr + (size_t)row * s_x + ch0);
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
                float2 f0 = __bfloat1622float2(p[0]);
                float2 f1 = __bfloat1622float2(p[1]);
                out4[0] = f0.x; out4[1] = f0.y; out4[2] = f1.x; out4[3] = f1.y;
            } else {
                int sidx = 3 + row; // row=-3 -> 0, -2 -> 1, -1 -> 2
                float4 sf = *reinterpret_cast<const float4*>(sec_ptr + (size_t)sidx * Ck + ch0);
                out4[0] = sf.x; out4[1] = sf.y; out4[2] = sf.z; out4[3] = sf.w;
            }
        };

        float cur[4], p1[4], p2[4], p3[4];
        load4(m, cur);
        load4(m - 1, p1);
        load4(m - 2, p2);
        load4(m - 3, p3);

        float val[4];
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __nv_bfloat16* wj = w_ptr + (ch0 + j) * 4;
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wj));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wj + 2));
            // lag3=p3*w[0], lag2=p2*w[1], lag1=p1*w[2], cur*w[3] + cur
            float s = fmaf(p3[j], w01.x, fmaf(p2[j], w01.y, fmaf(p1[j], w23.x, fmaf(cur[j], w23.y, cur[j]))));
            float v = __bfloat162float(__float2bfloat16(s * inv_scale));
            val[j] = v;
            sq = fmaf(v, v, sq);
        }
        sq = warp_sum32(sq);
        float mult = (warp == 0) ? fminf(qk_clip / (sqrtf(sq) + 1e-6f), 1.0f)
                                 : rsqrtf(sq * (1.0f / 128.0f) + eps);
        __nv_bfloat162 ob[2];
        ob[0] = __float22bfloat162_rn(make_float2(val[0] * mult, val[1] * mult));
        ob[1] = __float22bfloat162_rn(make_float2(val[2] * mult, val[3] * mult));
        uint2 packed = *reinterpret_cast<const uint2*>(ob);

        if (warp == 0) {
            *reinterpret_cast<uint2*>(k_vis + (size_t)hk * s_kvh + (size_t)(n_past + m) * 128 + lane * 4) = packed;
            if (m >= M - W) {
                int rslot = (L + m) % W;
                *reinterpret_cast<uint2*>(k_ring + (size_t)hk * s_krh + (size_t)rslot * 128 + lane * 4) = packed;
            }
        } else {
            *reinterpret_cast<uint2*>(v_vis + (size_t)hk * s_vvh + (size_t)(n_past + m) * 128 + lane * 4) = packed;
            if (m >= M - W) {
                int rslot = (L + m) % W;
                *reinterpret_cast<uint2*>(v_ring + (size_t)hk * s_vrh + (size_t)rslot * 128 + lane * 4) = packed;
            }
        }
    }

    // 1-launch fused chunk Global K+V sconv_dynamic(taps=4) + L2-clip(K) + RMSNorm(V) + direct KV cache write!
    __global__ void sconv_dynamic_kv_norm_chunk_kernel(
        const __nv_bfloat16* __restrict__ xk, int64_t s_xk,
        const __nv_bfloat16* __restrict__ dk, int64_t s_dk,
        const __nv_bfloat16* __restrict__ xv, int64_t s_xv,
        const __nv_bfloat16* __restrict__ dv, int64_t s_dv,
        const __nv_bfloat16* __restrict__ sk, int64_t s_sk_c, int64_t s_sk_t,
        const __nv_bfloat16* __restrict__ sv, int64_t s_sv_c, int64_t s_sv_t,
        const float* __restrict__ ks_sec,
        const float* __restrict__ vs_sec,
        __nv_bfloat16* __restrict__ k_cache, int64_t s_kch,
        __nv_bfloat16* __restrict__ v_cache, int64_t s_vch,
        int M, int Hk, int L,
        float inv_scale, float qk_clip, float eps
    ) {
        int m = blockIdx.x;
        int hk = blockIdx.y;
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int ch0 = hk * 128 + lane * 4;
        int Ck = Hk * 128;

        const __nv_bfloat16* x_ptr = (warp == 0) ? xk : xv;
        int64_t s_x = (warp == 0) ? s_xk : s_xv;
        const __nv_bfloat16* d_ptr = (warp == 0) ? dk : dv;
        int64_t s_d = (warp == 0) ? s_dk : s_dv;
        const __nv_bfloat16* s_ptr = (warp == 0) ? sk : sv;
        int64_t s_sc = (warp == 0) ? s_sk_c : s_sv_c;
        int64_t s_st = (warp == 0) ? s_sk_t : s_sv_t;
        const float* sec_ptr = (warp == 0) ? ks_sec : vs_sec;

        // Dynamic taps for (m, hk): lag 0..3
        float dw0 = __bfloat162float(d_ptr[(size_t)m * s_d + hk * 4 + 0]);
        float dw1 = __bfloat162float(d_ptr[(size_t)m * s_d + hk * 4 + 1]);
        float dw2 = __bfloat162float(d_ptr[(size_t)m * s_d + hk * 4 + 2]);
        float dw3 = __bfloat162float(d_ptr[(size_t)m * s_d + hk * 4 + 3]);

        auto load4 = [&](int row, float out4[4]) {
            if (row >= 0) {
                uint2 u = *reinterpret_cast<const uint2*>(x_ptr + (size_t)row * s_x + ch0);
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
                float2 f0 = __bfloat1622float2(p[0]);
                float2 f1 = __bfloat1622float2(p[1]);
                out4[0] = f0.x; out4[1] = f0.y; out4[2] = f1.x; out4[3] = f1.y;
            } else {
                int sidx = 3 + row;
                float4 sf = *reinterpret_cast<const float4*>(sec_ptr + (size_t)sidx * Ck + ch0);
                out4[0] = sf.x; out4[1] = sf.y; out4[2] = sf.z; out4[3] = sf.w;
            }
        };

        float cur[4], p1[4], p2[4], p3[4];
        load4(m, cur);
        load4(m - 1, p1);
        load4(m - 2, p2);
        load4(m - 3, p3);

        float val[4];
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t bc = (size_t)(ch0 + j) * s_sc;
            float sw0 = __bfloat162float(s_ptr[bc + 0 * s_st]) + dw0;
            float sw1 = __bfloat162float(s_ptr[bc + 1 * s_st]) + dw1;
            float sw2 = __bfloat162float(s_ptr[bc + 2 * s_st]) + dw2;
            float sw3 = __bfloat162float(s_ptr[bc + 3 * s_st]) + dw3;
            float s = fmaf(cur[j], sw0, fmaf(p1[j], sw1, fmaf(p2[j], sw2, fmaf(p3[j], sw3, cur[j]))));
            float v = __bfloat162float(__float2bfloat16(s * inv_scale));
            val[j] = v;
            sq = fmaf(v, v, sq);
        }
        sq = warp_sum32(sq);
        float mult = (warp == 0) ? fminf(qk_clip / (sqrtf(sq) + 1e-6f), 1.0f)
                                 : rsqrtf(sq * (1.0f / 128.0f) + eps);
        __nv_bfloat162 ob[2];
        ob[0] = __float22bfloat162_rn(make_float2(val[0] * mult, val[1] * mult));
        ob[1] = __float22bfloat162_rn(make_float2(val[2] * mult, val[3] * mult));
        uint2 packed = *reinterpret_cast<const uint2*>(ob);

        if (warp == 0) {
            *reinterpret_cast<uint2*>(k_cache + (size_t)hk * s_kch + (size_t)(L + m) * 128 + lane * 4) = packed;
        } else {
            *reinterpret_cast<uint2*>(v_cache + (size_t)hk * s_vch + (size_t)(L + m) * 128 + lane * 4) = packed;
        }
    }

    // Race-free 1-block epilogue updating 3-row f32 sconv state from last <= 3 raw rows of x (supports strided x!)
    __global__ void update_sconv3_pair_kernel(
        const __nv_bfloat16* __restrict__ x0, int64_t s_x0, float* __restrict__ sec0,
        const __nv_bfloat16* __restrict__ x1, int64_t s_x1, float* __restrict__ sec1,
        int M, int C
    ) {
        int is_1 = blockIdx.y;
        const __nv_bfloat16* x = is_1 ? x1 : x0;
        if (x == nullptr) return;
        int64_t sx = is_1 ? s_x1 : s_x0;
        float* sec = is_1 ? sec1 : sec0;
        int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= C) return;
        float n0, n1, n2;
        if (M >= 3) {
            n0 = __bfloat162float(x[(size_t)(M - 3) * sx + c]);
            n1 = __bfloat162float(x[(size_t)(M - 2) * sx + c]);
            n2 = __bfloat162float(x[(size_t)(M - 1) * sx + c]);
        } else if (M == 2) {
            n0 = sec[2 * C + c];
            n1 = __bfloat162float(x[0 * sx + c]);
            n2 = __bfloat162float(x[1 * sx + c]);
        } else if (M == 1) {
            n0 = sec[1 * C + c];
            n1 = sec[2 * C + c];
            n2 = __bfloat162float(x[0 * sx + c]);
        } else {
            return;
        }
        sec[0 * C + c] = n0;
        sec[1 * C + c] = n1;
        sec[2 * C + c] = n2;
    }

    // Fast vectorized uint4 4-tap static sconv for chunk prefill + optional fused residual add (carry bf16/f32, out bf16/f32)!
    template <bool HAS_CARRY, bool CARRY_F32, bool OUT_BF16>
    __global__ void sconv_static_chunk_vec8_add_kernel(
        const __nv_bfloat16* __restrict__ x,   // [M, C] contiguous
        const float* __restrict__ state,       // [3, C] f32
        const __nv_bfloat16* __restrict__ w,   // [C, 4]
        const void* __restrict__ carry,        // optional [M, C] bf16 or f32
        void* __restrict__ out,                // [M, C] bf16 or f32
        int M, int C, float inv_scale
    ) {
        int m_base = blockIdx.x * 8;
        int c0 = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
        if (c0 >= C) return;

        float w0[8], w1[8], w2[8], w3[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __nv_bfloat16* wj = w + (c0 + j) * 4;
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wj));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wj + 2));
            w0[j] = a.x; w1[j] = a.y; w2[j] = b.x; w3[j] = b.y;
        }

        auto load8 = [&](int row, float dst[8]) {
            if (row >= 0) {
                uint4 u = *reinterpret_cast<const uint4*>(x + (size_t)row * C + c0);
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(p[j]);
                    dst[2 * j] = f.x; dst[2 * j + 1] = f.y;
                }
            } else {
                int sidx = 3 + row;
                float4 f0 = *reinterpret_cast<const float4*>(state + (size_t)sidx * C + c0);
                float4 f1 = *reinterpret_cast<const float4*>(state + (size_t)sidx * C + c0 + 4);
                dst[0] = f0.x; dst[1] = f0.y; dst[2] = f0.z; dst[3] = f0.w;
                dst[4] = f1.x; dst[5] = f1.y; dst[6] = f1.z; dst[7] = f1.w;
            }
        };

        float r_m3[8], r_m2[8], r_m1[8], r_cur[8];
        load8(m_base - 3, r_m3);
        load8(m_base - 2, r_m2);
        load8(m_base - 1, r_m1);

        int m_end = (m_base + 8 < M) ? (m_base + 8) : M;
        for (int m = m_base; m < m_end; ++m) {
            load8(m, r_cur);
            float y[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                // Match BF16 sconv output rounding before residual add
                float sv = fmaf(r_m3[j], w0[j], fmaf(r_m2[j], w1[j], fmaf(r_m1[j], w2[j], fmaf(r_cur[j], w3[j], r_cur[j])))) * inv_scale;
                y[j] = __bfloat162float(__float2bfloat16(sv));
            }
            if constexpr (HAS_CARRY) {
                size_t off = (size_t)m * C + c0;
                if constexpr (CARRY_F32) {
                    const float4* cp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(carry) + off);
                    float4 c0v = cp[0], c1v = cp[1];
                    y[0] += c0v.x; y[1] += c0v.y; y[2] += c0v.z; y[3] += c0v.w;
                    y[4] += c1v.x; y[5] += c1v.y; y[6] += c1v.z; y[7] += c1v.w;
                } else {
                    uint4 cu = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(carry) + off);
                    const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&cu);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(cp[j]);
                        y[2 * j] += f.x; y[2 * j + 1] += f.y;
                    }
                }
            }
            size_t ooff = (size_t)m * C + c0;
            if constexpr (OUT_BF16) {
                __nv_bfloat162 ob[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ob[j] = __float22bfloat162_rn(make_float2(y[2 * j], y[2 * j + 1]));
                }
                *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(out) + ooff) = *reinterpret_cast<const uint4*>(ob);
            } else {
                float4* op = reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + ooff);
                op[0] = make_float4(y[0], y[1], y[2], y[3]);
                op[1] = make_float4(y[4], y[5], y[6], y[7]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                r_m3[j] = r_m2[j];
                r_m2[j] = r_m1[j];
                r_m1[j] = r_cur[j];
            }
        }
    }

    // Fused pass_reset message projection directly into slot-major [Q, M, H] BF16!
    // Eliminates the 3.74 GB FP32 matmul + 1.87 GB cast + 1.87 GB permute copy (18.7 GB -> 2.1 GB per 8k chunk!).
    __global__ void pass_reset_messages_chunk_kernel(
        const float* __restrict__ prev_vals,   // [M, K, H] f32
        const float* __restrict__ weights,     // [M, Q, K] f32
        __nv_bfloat16* __restrict__ out_msg,   // [Q, M, H] bf16
        int M, int K, int Q, int H
    ) {
        int m = blockIdx.x;
        int tid = threadIdx.x;  // 0..255
        __shared__ float sh_w[64 * 8];  // supports Q <= 64, K <= 8 (2 KB)
        int qk = Q * K;
        const float* wm = weights + (size_t)m * qk;
        for (int i = tid; i < qk; i += blockDim.x) {
            sh_w[i] = wm[i];
        }
        __syncthreads();

        int n_vec = H >> 3;
        const float* pvm = prev_vals + (size_t)m * K * H;
        for (int v = tid; v < n_vec; v += blockDim.x) {
            int c = v << 3;
            float pv[8][8];  // up to K <= 8
            for (int k = 0; k < K; ++k) {
                const float4* p = reinterpret_cast<const float4*>(pvm + (size_t)k * H + c);
                float4 a = p[0], b = p[1];
                pv[k][0] = a.x; pv[k][1] = a.y; pv[k][2] = a.z; pv[k][3] = a.w;
                pv[k][4] = b.x; pv[k][5] = b.y; pv[k][6] = b.z; pv[k][7] = b.w;
            }
            for (int q = 0; q < Q; ++q) {
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
                const float* wq = sh_w + q * K;
                for (int k = 0; k < K; ++k) {
                    float wk = wq[k];
                    s0 = fmaf(wk, pv[k][0], s0); s1 = fmaf(wk, pv[k][1], s1);
                    s2 = fmaf(wk, pv[k][2], s2); s3 = fmaf(wk, pv[k][3], s3);
                    s4 = fmaf(wk, pv[k][4], s4); s5 = fmaf(wk, pv[k][5], s5);
                    s6 = fmaf(wk, pv[k][6], s6); s7 = fmaf(wk, pv[k][7], s7);
                }
                __nv_bfloat162 ob[4] = {
                    __float22bfloat162_rn(make_float2(s0, s1)),
                    __float22bfloat162_rn(make_float2(s2, s3)),
                    __float22bfloat162_rn(make_float2(s4, s5)),
                    __float22bfloat162_rn(make_float2(s6, s7)),
                };
                *reinterpret_cast<uint4*>(out_msg + ((size_t)q * M + m) * H + c) = *reinterpret_cast<const uint4*>(ob);
            }
        }
    }

    // 1-thread epilogue converting amax_buf[0] -> gs_a = 2688 / max(amax, 1e-12) and alpha = inv_gs_b / gs_a
    __global__ void nvfp4_scales_from_amax_kernel(
        const float* __restrict__ amax_ptr,
        const float* __restrict__ inv_gs_b,
        float* __restrict__ gs_a_out,
        float* __restrict__ alpha_out
    ) {
        if (threadIdx.x == 0) {
            float am = fmaxf(amax_ptr[0], 1e-12f);
            float gs = 2688.0f / am;
            gs_a_out[0] = gs;
            alpha_out[0] = inv_gs_b[0] / gs;
        }
    }

    __global__ void msg_mix_rms_vec8_kernel(
        const void* __restrict__ h_ptr, bool h_f32,
        const void* __restrict__ m_ptr, bool m_f32,
        const void* __restrict__ fg_ptr, bool fg_f32,
        const void* __restrict__ nw_ptr, bool has_nw, bool nw_f32,
        void* __restrict__ out_ptr, bool out_bf16,
        int H, float eps
    ) {
        int row = blockIdx.x;
        int tid = threadIdx.x;
        __shared__ float sh_buf[4096];
        __shared__ float sh_red[4];

        size_t r_off = (size_t)row * H;
        size_t fg_off = (size_t)row * (2 * H);

        float sq = 0.0f;
        for (int c = tid * 8; c < H; c += 128 * 8) {
            float hv[8], mv[8], fv[8], gv[8];
            load8(h_ptr, r_off + c, h_f32, hv);
            load8(m_ptr, r_off + c, m_f32, mv);
            load8(fg_ptr, fg_off + c, fg_f32, fv);
            load8(fg_ptr, fg_off + H + c, fg_f32, gv);
            float res[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float r = (1.0f - tanhf(fv[j])) * hv[j] + tanhf(gv[j]) * mv[j];
                res[j] = r;
                sq = fmaf(r, r, sq);
            }
            if (has_nw) {
                float4* dst = reinterpret_cast<float4*>(sh_buf + c);
                dst[0] = make_float4(res[0], res[1], res[2], res[3]);
                dst[1] = make_float4(res[4], res[5], res[6], res[7]);
            } else if (out_bf16) {
                __nv_bfloat162 b[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) b[j] = __float22bfloat162_rn(make_float2(res[2 * j], res[2 * j + 1]));
                *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(out_ptr) + r_off + c) = *reinterpret_cast<const uint4*>(b);
            } else {
                float4* dst = reinterpret_cast<float4*>(reinterpret_cast<float*>(out_ptr) + r_off + c);
                dst[0] = make_float4(res[0], res[1], res[2], res[3]);
                dst[1] = make_float4(res[4], res[5], res[6], res[7]);
            }
        }
        if (!has_nw) return;

        float inv = rsqrtf(block_sum128(sq, sh_red) / (float)H + eps);
        for (int c = tid * 8; c < H; c += 128 * 8) {
            const float4* src = reinterpret_cast<const float4*>(sh_buf + c);
            float4 a = src[0], b = src[1];
            float r[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            float nw[8];
            load8(nw_ptr, c, nw_f32, nw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) r[j] = r[j] * inv * nw[j];
            if (out_bf16) {
                __nv_bfloat162 ob[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) ob[j] = __float22bfloat162_rn(make_float2(r[2 * j], r[2 * j + 1]));
                *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(out_ptr) + r_off + c) = *reinterpret_cast<const uint4*>(ob);
            } else {
                float4* dst = reinterpret_cast<float4*>(reinterpret_cast<float*>(out_ptr) + r_off + c);
                dst[0] = make_float4(r[0], r[1], r[2], r[3]);
                dst[1] = make_float4(r[4], r[5], r[6], r[7]);
            }
        }
    }

    // =========================================================================
    // 8. v9 Fusion & Multi-Lane Kernels:
    //    - dflash2_walk_sampled_kernel (1 warp/lane, 0.015 ms for B=8!)
    //    - rel_logits_rows_tc_kernel (Tensor Core m16n8k16, 100% row-invariant!)
    //    - sconv_static_multi_kernel / sconv_static_multi_kv_norm_kernel / sconv_dynamic_multi_kv_norm_kernel
    //    - commit_inkling2_all_kernel (1 launch commits ALL 48 visits per slot!)
    // =========================================================================

    __global__ void dflash2_walk_sampled_kernel(
        const int64_t* __restrict__ ids,     // [B, S, 16]
        const float* __restrict__ sc,        // [B, S, 16, 16]
        const float* __restrict__ u,         // [B, S] (ignored when inv_t <= 0)
        float* __restrict__ out4,            // [B, S, 4]
        float* __restrict__ q_probs,         // [B, S, 16] (written when inv_t > 0)
        int S, float inv_t
    ) {
        int b = blockIdx.x;
        int lane = threadIdx.x;  // 0..31 (lanes 0..15 active)
        int prev = 0;
        for (int s = 0; s < S; ++s) {
            int p_idx = (s == 0) ? 0 : prev;
            size_t bs = (size_t)b * S + s;
            float raw = (lane < 16) ? sc[bs * 256 + p_idx * 16 + lane] : -1e38f;
            float raw_max = warp_max32(raw);
            float raw_e = (lane < 16) ? expf(raw - raw_max) : 0.0f;
            float raw_sum = warp_sum32(raw_e);
            float raw_p = (raw_sum > 0.0f) ? (raw_e / raw_sum) : 0.0f;
            float conf = warp_max32(raw_p);

            int pick = 0;
            int alt_idx = 0;
            float p1 = 0.0f;
            if (inv_t > 0.0f) {
                float sc_t = (lane < 16) ? (raw * inv_t) : -1e38f;
                float t_max = warp_max32(sc_t);
                float q_e = (lane < 16) ? expf(sc_t - t_max) : 0.0f;
                float q_sum = warp_sum32(q_e);
                float q_s = (q_sum > 0.0f) ? (q_e / q_sum) : 0.0f;
                if (lane < 16) q_probs[bs * 16 + lane] = q_s;
                float cdf = q_s;
                #pragma unroll
                for (int d = 1; d < 16; d <<= 1) {
                    float up = __shfl_up_sync(0xFFFFFFFFu, cdf, d);
                    if (lane >= d && lane < 16) cdf += up;
                }
                float us = u[bs];
                unsigned le_mask = __ballot_sync(0xFFFFFFFFu, lane < 16 && cdf <= us);
                pick = __popc(le_mask);
                if (pick >= 16) pick = 15;
                float alt_v = (lane < 16 && lane != pick) ? q_s : -1.0f;
                float alt_max = warp_max32(alt_v);
                unsigned alt_mask = __ballot_sync(0xFFFFFFFFu, lane < 16 && lane != pick && alt_v == alt_max);
                alt_idx = (alt_mask != 0u) ? (__ffs(alt_mask) - 1) : ((pick == 0) ? 1 : 0);
                p1 = alt_max;
            } else {
                unsigned pick_mask = __ballot_sync(0xFFFFFFFFu, lane < 16 && raw == raw_max);
                pick = (pick_mask != 0u) ? (__ffs(pick_mask) - 1) : 0;
                float alt_v = (lane < 16 && lane != pick) ? raw_p : -1.0f;
                float alt_max = warp_max32(alt_v);
                unsigned alt_mask = __ballot_sync(0xFFFFFFFFu, lane < 16 && lane != pick && alt_v == alt_max);
                alt_idx = (alt_mask != 0u) ? (__ffs(alt_mask) - 1) : ((pick == 0) ? 1 : 0);
                p1 = alt_max;
            }
            if (lane == 0) {
                const int64_t* id_row = ids + bs * 16;
                float* o_row = out4 + bs * 4;
                o_row[0] = (float)id_row[pick];
                o_row[1] = conf;
                o_row[2] = (float)id_row[alt_idx];
                o_row[3] = p1;
            }
            prev = pick;
        }
    }

    // Exact ATen Philox4x32-10 Gumbel noise at token id `j` matching `engine/keyed_noise.py` bit-for-bit.
    __device__ __forceinline__ float aten_philox_gumbel(int64_t j, uint64_t key, int64_t S) {
        int64_t it = j / (4 * S);
        int64_t rem = j - it * (4 * S);
        int ii = (int)(rem / S);
        int64_t idx = rem - (int64_t)ii * S;
        uint32_t c0 = (uint32_t)it, c1 = 0u, c2 = (uint32_t)idx, c3 = 0u;
        uint32_t k0 = (uint32_t)(key & 0xFFFFFFFFull), k1 = (uint32_t)(key >> 32);
        #pragma unroll
        for (int r = 0; r < 10; ++r) {
            uint64_t p0 = (uint64_t)c0 * 0xD2511F53ull;
            uint64_t p1 = (uint64_t)c2 * 0xCD9E8D57ull;
            uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
            uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
            c0 = hi1 ^ c1 ^ k0;
            c1 = lo1;
            c2 = hi0 ^ c3 ^ k1;
            c3 = lo0;
            if (r < 9) {
                k0 += 0x9E3779B9u;
                k1 += 0xBB67AE85u;
            }
        }
        uint32_t w = (ii == 0) ? c0 : ((ii == 1) ? c1 : ((ii == 2) ? c2 : c3));
        float u = __fmaf_rn((float)w, 2.3283064365386963e-10f, 1.1641532182693481e-10f);
        if (u == 1.0f) u = 0.0f;
        return -logf(-logf(fmaxf(u, 1e-20f)));
    }

    // 1-warp/lane lossless sequential without-replacement multi-sibling DFlash2 tree walker (`E <= 16`).
    // Supports greedy (`inv_t <= 0`), unseeded q-aware (`noise_keys == nullptr`), and seeded coupled Gumbel (`noise_keys != nullptr`).
    __global__ void dflash2_tree_walk_kernel(
        const int64_t* __restrict__ ids,        // [B, S, 16]
        const float* __restrict__ sc,           // [B, S, 16, 16]
        const float* __restrict__ u,            // [B, E]
        const int32_t* __restrict__ edge_par,   // [E] parent node in 0..E
        const int32_t* __restrict__ edge_slot,  // [E] draft slot in 0..S-1
        const int64_t* __restrict__ noise_keys, // optional [B, S] keyed Philox seeds (nullptr -> unseeded)
        int64_t* __restrict__ out_tok,          // [B, E]
        float* __restrict__ out_q,              // [B, E, 16]
        uint8_t* __restrict__ out_valid_q,      // [B, E]
        int S, int E, float inv_t, int64_t S_policy
    ) {
        int b = blockIdx.x;
        int lane = threadIdx.x;  // 0..31 (lanes 0..15 active)
        uint16_t used_mask[17];
        int node_cand[17];
        #pragma unroll
        for (int i = 0; i < 17; ++i) {
            used_mask[i] = 0;
            node_cand[i] = 0;
        }
        for (int e = 0; e < E; ++e) {
            int pnode = edge_par[e];
            int s = edge_slot[e];
            int prev = (s == 0) ? 0 : node_cand[pnode];
            uint16_t used = used_mask[pnode];
            bool avail = (lane < 16) && (((used >> lane) & 1u) == 0u);
            size_t bs = (size_t)b * S + s;
            size_t be = (size_t)b * E + e;
            float raw = (lane < 16) ? sc[bs * 256 + prev * 16 + lane] : -1e38f;
            int pick = 0;
            uint8_t valid_q = 0;
            if (noise_keys != nullptr && inv_t > 0.0f) {
                // Seeded coupled Gumbel-max over candidate set using target's exact position-keyed Philox noise.
                float sc_t = avail ? (raw * inv_t) : -1e38f;
                float t_max = warp_max32(sc_t);
                float q_e = avail ? expf(sc_t - t_max) : 0.0f;
                float q_sum = warp_sum32(q_e);
                float lse = t_max + logf(fmaxf(q_sum, 1e-38f));
                float g = (lane < 16) ? aten_philox_gumbel(ids[bs * 16 + lane], (uint64_t)noise_keys[bs], S_policy) : -1e38f;
                float score = avail ? ((sc_t - lse) + g) : -1e38f;
                float best = warp_max32(score);
                unsigned pm = __ballot_sync(0xFFFFFFFFu, avail && (score == best));
                unsigned av_mask = __ballot_sync(0xFFFFFFFFu, avail);
                pick = (pm != 0u) ? (__ffs(pm) - 1) : ((av_mask != 0u) ? (__ffs(av_mask) - 1) : 0);
                if (lane < 16) out_q[be * 16 + lane] = 0.0f;
                valid_q = 0;
            } else if (inv_t > 0.0f) {
                float sc_t = avail ? (raw * inv_t) : -1e38f;
                float t_max = warp_max32(sc_t);
                float q_e = avail ? expf(sc_t - t_max) : 0.0f;
                float q_sum = warp_sum32(q_e);
                bool has_mass = (q_sum > 1e-12f);
                float q_s = (avail && has_mass) ? (q_e / q_sum) : 0.0f;
                if (lane < 16) out_q[be * 16 + lane] = q_s;
                if (has_mass) {
                    float cdf = q_s;
                    #pragma unroll
                    for (int d = 1; d < 16; d <<= 1) {
                        float up = __shfl_up_sync(0xFFFFFFFFu, cdf, d);
                        if (lane >= d && lane < 16) cdf += up;
                    }
                    float us = u[be];
                    unsigned gt_mask = __ballot_sync(0xFFFFFFFFu, avail && (cdf > us));
                    unsigned av_mask = __ballot_sync(0xFFFFFFFFu, avail);
                    pick = (gt_mask != 0u) ? (__ffs(gt_mask) - 1) : ((av_mask != 0u) ? (31 - __clz(av_mask)) : 0);
                    valid_q = 1;
                } else {
                    unsigned av_mask = __ballot_sync(0xFFFFFFFFu, avail);
                    pick = (av_mask != 0u) ? (__ffs(av_mask) - 1) : 0;
                    valid_q = 0;
                }
            } else {
                float r_av = avail ? raw : -1e38f;
                float r_max = warp_max32(r_av);
                unsigned pm = __ballot_sync(0xFFFFFFFFu, avail && (r_av == r_max));
                unsigned av_mask = __ballot_sync(0xFFFFFFFFu, avail);
                pick = (pm != 0u) ? (__ffs(pm) - 1) : ((av_mask != 0u) ? (__ffs(av_mask) - 1) : 0);
                if (lane < 16) out_q[be * 16 + lane] = 0.0f;
                valid_q = 0;
            }
            used_mask[pnode] = (uint16_t)(used | (uint16_t)(1u << pick));
            node_cand[e + 1] = pick;
            if (lane == 0) {
                out_tok[be] = ids[bs * 16 + pick];
                out_valid_q[be] = valid_q;
            }
        }
    }

    // Tensor-Core row-invariant [M, Hq, 16] @ [Hq, 16, E] -> [M, Hq, E] bf16 (K=16 -> 1 MMA per tile!)
    template <int M_TILES>
    __global__ void rel_logits_rows_tc_kernel(
        const __nv_bfloat16* __restrict__ RH,  // [M, Hq, 16]
        const __nv_bfloat16* __restrict__ RP,  // [Hq, 16, E] or [16, E]
        __nv_bfloat16* __restrict__ OUT,       // [M, Hq, E]
        int64_t s_rh_m, int64_t s_rh_h,
        int64_t s_rp_h, int64_t s_rp_r,
        int64_t s_out_m, int64_t s_out_h,
        int M, int E
    ) {
        int e0 = blockIdx.x * 64;
        int h = blockIdx.y;
        int tid = threadIdx.x;  // 0..127 (4 warps)
        int warp = tid >> 5;
        int lane = tid & 31;
        int group = lane >> 2;
        int t4 = lane & 3;

        __shared__ __align__(128) __nv_bfloat16 smRH[M_TILES * 16][16];
        __shared__ __align__(128) __nv_bfloat16 smRP[64][20];  // stride 20 -> 0 bank conflicts

        constexpr int RH_U4 = M_TILES * 16 * 2;
        for (int idx = tid; idx < RH_U4; idx += 128) {
            int r = idx >> 1;
            int c8 = (idx & 1) << 3;
            *reinterpret_cast<uint4*>(&smRH[r][c8]) = (r < M)
                ? *reinterpret_cast<const uint4*>(RH + (size_t)r * s_rh_m + (size_t)h * s_rh_h + c8)
                : make_uint4(0, 0, 0, 0);
        }
        // Load RP[h, 0..15, e0..e0+63]: 128 threads x 8 bf16 = 1024 bf16 in 1 uint4 load/thread!
        {
            int rr = tid >> 3;         // 0..15
            int cc = (tid & 7) << 3;   // 0, 8, ..., 56
            bool ok = (e0 + cc + 7) < E;
            if (ok) {
                uint4 u = *reinterpret_cast<const uint4*>(RP + (size_t)h * s_rp_h + (size_t)rr * s_rp_r + e0 + cc);
                const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&u);
                #pragma unroll
                for (int j = 0; j < 8; ++j) smRP[cc + j][rr] = p[j];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int ee = e0 + cc + j;
                    smRP[cc + j][rr] = (ee < E) ? RP[(size_t)h * s_rp_h + (size_t)rr * s_rp_r + ee] : __float2bfloat16(0.0f);
                }
            }
        }
        __syncthreads();

        int c0 = warp * 16 + group;
        int c1 = c0 + 8;
        uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&smRP[c0][t4 * 2]);
        uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&smRP[c0][8 + t4 * 2]);
        uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&smRP[c1][t4 * 2]);
        uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&smRP[c1][8 + t4 * 2]);

        int ce0 = e0 + warp * 16 + t4 * 2;
        int ce1 = ce0 + 8;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smRH[r0][t4 * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smRH[r1][t4 * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smRH[r0][8 + t4 * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smRH[r1][8 + t4 * 2]);
            float d0[4] = {0.f, 0.f, 0.f, 0.f};
            float d1[4] = {0.f, 0.f, 0.f, 0.f};
            mma_bf16_m16n8k16(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_0, b1_0);
            mma_bf16_m16n8k16(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0_1, b1_1);
            if (r0 < M) {
                __nv_bfloat16* orow = OUT + (size_t)r0 * s_out_m + (size_t)h * s_out_h;
                if (ce0 + 1 < E) *reinterpret_cast<__nv_bfloat162*>(orow + ce0) = __float22bfloat162_rn(make_float2(d0[0], d0[1]));
                else if (ce0 < E) orow[ce0] = __float2bfloat16(d0[0]);
                if (ce1 + 1 < E) *reinterpret_cast<__nv_bfloat162*>(orow + ce1) = __float22bfloat162_rn(make_float2(d1[0], d1[1]));
                else if (ce1 < E) orow[ce1] = __float2bfloat16(d1[0]);
            }
            if (r1 < M) {
                __nv_bfloat16* orow = OUT + (size_t)r1 * s_out_m + (size_t)h * s_out_h;
                if (ce0 + 1 < E) *reinterpret_cast<__nv_bfloat162*>(orow + ce0) = __float22bfloat162_rn(make_float2(d0[2], d0[3]));
                else if (ce0 < E) orow[ce0] = __float2bfloat16(d0[2]);
                if (ce1 + 1 < E) *reinterpret_cast<__nv_bfloat162*>(orow + ce1) = __float22bfloat162_rn(make_float2(d1[2], d1[3]));
                else if (ce1 < E) orow[ce1] = __float2bfloat16(d1[2]);
            }
        }
    }

    // Multi-lane batched static short conv (taps=4, S=3) — replaces 8 serialized post_attn / post_mlp launches with 1!
    __global__ void sconv_static_multi_kernel(
        const __nv_bfloat16* __restrict__ X,       // [M_tot, C]
        const void* __restrict__ W, bool w_f32,    // [C, 4]
        const int64_t* __restrict__ sec_ptrs,      // [B] float*
        const int64_t* __restrict__ sc_ptrs,       // [B] float* (or 0)
        const int64_t* __restrict__ csrc_ptrs,     // [B] int32_t*
        const int32_t* __restrict__ lane_of_row,   // [M_tot]
        const int32_t* __restrict__ local_row,     // [M_tot]
        const int32_t* __restrict__ row_base,      // [M_tot]
        const int32_t* __restrict__ lane_m,        // [B]
        __nv_bfloat16* __restrict__ OUT,           // [M_tot, C]
        int C, float inv_scale, bool write_flag
    ) {
        int r_glob = blockIdx.x;
        int c = blockIdx.y * blockDim.x + threadIdx.x;
        if (c >= C) return;

        int lane = lane_of_row[r_glob];
        int lr = local_row[r_glob];
        int rbase = row_base[r_glob];
        float* sec = reinterpret_cast<float*>(sec_ptrs[lane]);
        float* sc = reinterpret_cast<float*>(sc_ptrs[lane]);
        const int32_t* csrc = reinterpret_cast<const int32_t*>(csrc_ptrs[lane]) + lr * 3;
        bool write_one = write_flag && (lane_m[lane] == 1);

        float cur = __bfloat162float(X[(size_t)r_glob * C + c]);
        if (sc != nullptr) sc[(size_t)lr * C + c] = cur;

        float s0 = sec[(size_t)0 * C + c];
        float s1 = sec[(size_t)1 * C + c];
        float s2 = sec[(size_t)2 * C + c];

        auto load_w = [&](int t) -> float {
            size_t idx = (size_t)c * 4 + t;
            return w_f32 ? reinterpret_cast<const float*>(W)[idx]
                         : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(W)[idx]);
        };

        float acc = cur * load_w(3);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int src = csrc[k];
            float val;
            if (src >= 0) {
                val = __bfloat162float(X[(size_t)(rbase + src) * C + c]);
            } else {
                int si = -1 - src;
                val = (si == 0) ? s0 : ((si == 1) ? s1 : s2);
            }
            acc += val * load_w(k);
        }
        OUT[(size_t)r_glob * C + c] = __float2bfloat16((acc + cur) * inv_scale);

        if (write_one) {
            sec[(size_t)0 * C + c] = s1;
            sec[(size_t)1 * C + c] = s2;
            sec[(size_t)2 * C + c] = cur;
        }
    }

    // 1-launch fused multi-lane SWA K+V sconv_static + L2-clip (K) / RMSNorm (V) + write bk/bv (and shift/ring on write_one)!
    __global__ void sconv_static_multi_kv_norm_kernel(
        const __nv_bfloat16* __restrict__ XK,      // [M_tot, Hk * 128]
        const __nv_bfloat16* __restrict__ XV,      // [M_tot, Hk * 128]
        const void* __restrict__ WK, bool wk_f32,  // [Hk * 128, 4]
        const void* __restrict__ WV, bool wv_f32,  // [Hk * 128, 4]
        const int64_t* __restrict__ ks_sec_ptrs, const int64_t* __restrict__ ks_sc_ptrs,
        const int64_t* __restrict__ vs_sec_ptrs, const int64_t* __restrict__ vs_sc_ptrs,
        const int64_t* __restrict__ kr_ptrs,     const int64_t* __restrict__ vr_ptrs,
        const int64_t* __restrict__ bk_ptrs,     const int64_t* __restrict__ bv_ptrs,
        const int64_t* __restrict__ csrc_ptrs,   const int64_t* __restrict__ slot_ptrs,
        const int32_t* __restrict__ lane_of_row,
        const int32_t* __restrict__ local_row,
        const int32_t* __restrict__ row_base,
        const int32_t* __restrict__ lane_m,
        int Hk, int W, int bk_rows, float inv_scale, float qk_clip, float eps, bool write_flag
    ) {
        int r_glob = blockIdx.x;
        int by = blockIdx.y;  // 0..Hk-1 => K, Hk..2*Hk-1 => V
        bool is_v = (by >= Hk);
        int hk = is_v ? (by - Hk) : by;
        int d = threadIdx.x;  // 0..127
        int C = Hk * 128;
        int c = hk * 128 + d;

        int lane = lane_of_row[r_glob];
        int lr = local_row[r_glob];
        int rbase = row_base[r_glob];
        const __nv_bfloat16* X = is_v ? XV : XK;
        const void* W_w = is_v ? WV : WK;
        bool w_f32 = is_v ? wv_f32 : wk_f32;
        float* sec = reinterpret_cast<float*>(is_v ? vs_sec_ptrs[lane] : ks_sec_ptrs[lane]);
        float* sc = reinterpret_cast<float*>(is_v ? vs_sc_ptrs[lane] : ks_sc_ptrs[lane]);
        __nv_bfloat16* dst_b = reinterpret_cast<__nv_bfloat16*>(is_v ? bv_ptrs[lane] : bk_ptrs[lane]);
        const int32_t* csrc = reinterpret_cast<const int32_t*>(csrc_ptrs[lane]) + lr * 3;
        bool write_one = write_flag && (lane_m[lane] == 1);

        float cur = __bfloat162float(X[(size_t)r_glob * C + c]);
        if (sc != nullptr) sc[(size_t)lr * C + c] = cur;

        float s0 = sec[(size_t)0 * C + c];
        float s1 = sec[(size_t)1 * C + c];
        float s2 = sec[(size_t)2 * C + c];

        auto load_w = [&](int t) -> float {
            size_t idx = (size_t)c * 4 + t;
            return w_f32 ? reinterpret_cast<const float*>(W_w)[idx]
                         : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(W_w)[idx]);
        };

        float acc = cur * load_w(3);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int src = csrc[k];
            float val;
            if (src >= 0) {
                val = __bfloat162float(X[(size_t)(rbase + src) * C + c]);
            } else {
                int si = -1 - src;
                val = (si == 0) ? s0 : ((si == 1) ? s1 : s2);
            }
            acc += val * load_w(k);
        }
        float y = __bfloat162float(__float2bfloat16((acc + cur) * inv_scale));
        __shared__ float sh_red[4];
        float sq = block_sum128(y * y, sh_red);
        float scale = is_v ? rsqrtf(sq * (1.0f / 128.0f) + eps)
                           : fminf(1.0f, qk_clip / (sqrtf(sq) + 1e-6f));
        __nv_bfloat16 kv_out = __float2bfloat16(y * scale);
        dst_b[((size_t)hk * bk_rows + lr) * 128 + d] = kv_out;

        if (write_one) {
            sec[(size_t)0 * C + c] = s1;
            sec[(size_t)1 * C + c] = s2;
            sec[(size_t)2 * C + c] = cur;
            int64_t slot = reinterpret_cast<const int64_t*>(slot_ptrs[lane])[lr];
            int64_t ring_pos = slot % (int64_t)W;
            __nv_bfloat16* ring_dst = reinterpret_cast<__nv_bfloat16*>(is_v ? vr_ptrs[lane] : kr_ptrs[lane]);
            ring_dst[((size_t)hk * W + ring_pos) * 128 + d] = kv_out;
        }
    }

    // 1-launch fused multi-lane Global K+V sconv_dynamic + L2-clip (K) / RMSNorm (V) + scatter into KV cache!
    __global__ void sconv_dynamic_multi_kv_norm_kernel(
        const __nv_bfloat16* __restrict__ XK, const __nv_bfloat16* __restrict__ DK,
        const __nv_bfloat16* __restrict__ XV, const __nv_bfloat16* __restrict__ DV,
        const void* __restrict__ SK, bool sk_f32, int64_t sk_sc, int64_t sk_st,
        const void* __restrict__ SV, bool sv_f32, int64_t sv_sc, int64_t sv_st,
        const int64_t* __restrict__ ks_sec_ptrs, const int64_t* __restrict__ ks_sc_ptrs,
        const int64_t* __restrict__ vs_sec_ptrs, const int64_t* __restrict__ vs_sc_ptrs,
        const int64_t* __restrict__ kc_ptrs,     const int64_t* __restrict__ vc_ptrs,
        const int64_t* __restrict__ csrc_ptrs,   const int64_t* __restrict__ slot_ptrs,
        const int32_t* __restrict__ lane_of_row,
        const int32_t* __restrict__ local_row,
        const int32_t* __restrict__ row_base,
        const int32_t* __restrict__ lane_m,
        int Hk, int64_t k_stride_h, const int64_t* __restrict__ k_stride_h_ptrs,
        float inv_scale, float qk_clip, float eps, bool write_flag
    ) {
        int r_glob = blockIdx.x;
        int by = blockIdx.y;
        bool is_v = (by >= Hk);
        int hk = is_v ? (by - Hk) : by;
        int d = threadIdx.x;  // 0..127
        int C = Hk * 128;
        int c = hk * 128 + d;

        int lane = lane_of_row[r_glob];
        int lr = local_row[r_glob];
        int rbase = row_base[r_glob];
        const __nv_bfloat16* X = is_v ? XV : XK;
        const __nv_bfloat16* DW = is_v ? DV : DK;
        const void* SW = is_v ? SV : SK;
        bool sw_f32 = is_v ? sv_f32 : sk_f32;
        int64_t sw_sc = is_v ? sv_sc : sk_sc;
        int64_t sw_st = is_v ? sv_st : sk_st;
        float* sec = reinterpret_cast<float*>(is_v ? vs_sec_ptrs[lane] : ks_sec_ptrs[lane]);
        float* sc = reinterpret_cast<float*>(is_v ? vs_sc_ptrs[lane] : ks_sc_ptrs[lane]);
        __nv_bfloat16* kv_dst = reinterpret_cast<__nv_bfloat16*>(is_v ? vc_ptrs[lane] : kc_ptrs[lane]);
        const int32_t* csrc = reinterpret_cast<const int32_t*>(csrc_ptrs[lane]) + lr * 3;
        int64_t slot = reinterpret_cast<const int64_t*>(slot_ptrs[lane])[lr];
        bool write_one = write_flag && (lane_m[lane] == 1);

        float cur = __bfloat162float(X[(size_t)r_glob * C + c]);
        if (sc != nullptr) sc[(size_t)lr * C + c] = cur;

        float s0 = sec[(size_t)0 * C + c];
        float s1 = sec[(size_t)1 * C + c];
        float s2 = sec[(size_t)2 * C + c];

        auto load_sw = [&](int lag) -> float {
            size_t idx = (size_t)c * sw_sc + (size_t)lag * sw_st;
            return sw_f32 ? reinterpret_cast<const float*>(SW)[idx]
                          : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(SW)[idx]);
        };
        const __nv_bfloat16* dw_row = DW + (size_t)r_glob * (Hk * 4) + hk * 4;
        float acc = cur * (load_sw(0) + __bfloat162float(dw_row[0]));
        #pragma unroll
        for (int lag = 1; lag < 4; ++lag) {
            int k_csrc = 3 - lag;
            int src = csrc[k_csrc];
            float val;
            if (src >= 0) {
                val = __bfloat162float(X[(size_t)(rbase + src) * C + c]);
            } else {
                int si = -1 - src;
                val = (si == 0) ? s0 : ((si == 1) ? s1 : s2);
            }
            acc += val * (load_sw(lag) + __bfloat162float(dw_row[lag]));
        }
        float y = __bfloat162float(__float2bfloat16((acc + cur) * inv_scale));
        __shared__ float sh_red[4];
        float sq = block_sum128(y * y, sh_red);
        float scale = is_v ? rsqrtf(sq * (1.0f / 128.0f) + eps)
                           : fminf(1.0f, qk_clip / (sqrtf(sq) + 1e-6f));
        int64_t kh_st = (k_stride_h_ptrs != nullptr) ? k_stride_h_ptrs[lane] : k_stride_h;
        kv_dst[(size_t)hk * kh_st + (size_t)slot * 128 + d] = __float2bfloat16(y * scale);

        if (write_one) {
            sec[(size_t)0 * C + c] = s1;
            sec[(size_t)1 * C + c] = s2;
            sec[(size_t)2 * C + c] = cur;
        }
    }

    // Zero-spill SM121a native CUDA GQA (REP=16, D=128) multi-lane split-K decode/verify attention!
    // 64 threads = 2 warps = 2 tokens per CTA; each warp owns 1 token's [16, 128] Q matrix independently
    // -> 100% bitwise M=1 == M=K == Multi-Lane invariant, 0 register spills, overlapped cp.async K/V!
    __global__ void rel_sink_attn_rows_multi_sm121_kernel(
        const __nv_bfloat16* __restrict__ Q,          // [M_tot, Hq, 128]
        const int64_t* __restrict__ kc_ptrs,
        const int64_t* __restrict__ vc_ptrs,
        const int64_t* __restrict__ kb_ptrs,
        const int64_t* __restrict__ vb_ptrs,
        const __nv_bfloat16* __restrict__ REL_LG,     // [M_tot, Hq, rel_extent]
        const __nv_bfloat16* __restrict__ SNK,        // [M_tot, Hq]
        const int64_t* __restrict__ pos_ptrs,
        const int64_t* __restrict__ ctl_ptrs,
        const int64_t* __restrict__ anc_ptrs,
        const int32_t* __restrict__ m_offs,           // [B + 1]
        float* __restrict__ PM,                       // [M_tot * Hq * ns] (unused if ns==1)
        float* __restrict__ PL,                       // [M_tot * Hq * ns]
        float* __restrict__ PACC,                     // [M_tot * Hq * ns, 128]
        __nv_bfloat16* __restrict__ OUT,              // [M_tot, Hq * 128]
        int64_t s_qm, int64_t s_qh,
        int64_t s_kch, int64_t s_kcr, int64_t s_vch, int64_t s_vcr,
        int64_t s_kbh, int64_t s_kbr, int64_t s_vbh, int64_t s_vbr,
        int64_t s_lg_m, int64_t s_lg_h,
        int64_t s_sk_m, int64_t s_sk_h,
        int64_t s_ctl, int64_t s_anc, int na,
        int n_rg_lane, int Hq, int window, bool has_blk, int rel_extent,
        int split_kv, int ns, float scale_l2
    ) {
        int pid0 = blockIdx.x;
        int lane_id = pid0 / n_rg_lane;
        int rg = pid0 - lane_id * n_rg_lane;
        int hk = blockIdx.y;
        int s = blockIdx.z;

        int m0_lane = m_offs[lane_id];
        int M = m_offs[lane_id + 1] - m0_lane;
        int r0 = rg * 2;
        if (r0 >= M) return;

        int tid = threadIdx.x;  // 0..63 (2 warps)
        int warp = tid >> 5;    // 0 or 1
        int lane = tid & 31;
        int group = lane >> 2;  // 0..7
        int t4 = lane & 3;      // 0..3

        int r_loc = r0 + warp;
        bool q_valid = (r_loc < M);
        int r_glob = m0_lane + (q_valid ? r_loc : r0);

        const __nv_bfloat16* KC = reinterpret_cast<const __nv_bfloat16*>(kc_ptrs[lane_id]) + (size_t)hk * s_kch;
        const __nv_bfloat16* VC = reinterpret_cast<const __nv_bfloat16*>(vc_ptrs[lane_id]) + (size_t)hk * s_vch;
        const __nv_bfloat16* KB = reinterpret_cast<const __nv_bfloat16*>(kb_ptrs[lane_id]) + (size_t)hk * s_kbh;
        const __nv_bfloat16* VB = reinterpret_cast<const __nv_bfloat16*>(vb_ptrs[lane_id]) + (size_t)hk * s_vbh;
        const int64_t* POS = reinterpret_cast<const int64_t*>(pos_ptrs[lane_id]);
        const int32_t* CTL = reinterpret_cast<const int32_t*>(ctl_ptrs[lane_id]);
        const int32_t* ANC = reinterpret_cast<const int32_t*>(anc_ptrs[lane_id]);

        int64_t L = (int64_t)CTL[(size_t)r0 * s_ctl + 1];
        int64_t total_kv = q_valid ? (int64_t)CTL[(size_t)r_loc * s_ctl] : 0;
        int64_t q_pos = q_valid ? POS[r_loc] : 0;

        __shared__ int64_t sh_kvlo[2];
        __shared__ int64_t sh_hi[2];
        __shared__ int sh_diff;
        if (lane == 0) {
            int64_t kv_lo = (window > 0 && q_valid) ? max((int64_t)0, total_kv - (int64_t)window) : (int64_t)0;
            sh_kvlo[warp] = q_valid ? kv_lo : ((int64_t)1 << 60);
            sh_hi[warp] = q_valid ? total_kv : (int64_t)0;
        }
        __syncthreads();

        int64_t min_kv_lo = min(sh_kvlo[0], sh_kvlo[1]);
        int64_t s_start, row_lo, row_hi;
        if (window > 0) {
            int64_t kv_lo = q_valid ? max((int64_t)0, total_kv - (int64_t)window) : (int64_t)0;
            if (ns == 1) {
                s_start = (min_kv_lo / 64LL) * 64LL;
                row_lo = kv_lo;
                row_hi = total_kv;
            } else {
                int64_t base = (min_kv_lo / (int64_t)split_kv) * (int64_t)split_kv;
                s_start = base + (int64_t)s * (int64_t)split_kv;
                row_lo = max(kv_lo, s_start);
                row_hi = min(total_kv, s_start + (int64_t)split_kv);
            }
        } else {
            s_start = (int64_t)s * (int64_t)split_kv;
            row_lo = s_start;
            row_hi = (ns == 1) ? total_kv : min(total_kv, s_start + (int64_t)split_kv);
        }
        if (lane == 0) sh_hi[warp] = q_valid ? row_hi : 0LL;
        __syncthreads();
        int64_t max_hi = max(sh_hi[0], sh_hi[1]);

        int h0 = hk * 16 + group;
        int h1 = h0 + 8;

        if (s_start >= max_hi) {
            if (q_valid) {
                if (ns > 1) {
                    size_t sl0 = ((size_t)r_glob * Hq + h0) * ns + s;
                    size_t sl1 = ((size_t)r_glob * Hq + h1) * ns + s;
                    if (t4 == 0) {
                        PM[sl0] = -1e38f; PL[sl0] = 0.0f;
                        PM[sl1] = -1e38f; PL[sl1] = 0.0f;
                    }
                    #pragma unroll
                    for (int di = 0; di < 16; ++di) {
                        int c = di * 8 + t4 * 2;
                        *reinterpret_cast<float2*>(PACC + sl0 * 128 + c) = make_float2(0.0f, 0.0f);
                        *reinterpret_cast<float2*>(PACC + sl1 * 128 + c) = make_float2(0.0f, 0.0f);
                    }
                } else {
                    __nv_bfloat16* o0 = OUT + (size_t)r_glob * (Hq * 128) + h0 * 128;
                    __nv_bfloat16* o1 = OUT + (size_t)r_glob * (Hq * 128) + h1 * 128;
                    __nv_bfloat162 z = __float22bfloat162_rn(make_float2(0.0f, 0.0f));
                    #pragma unroll
                    for (int di = 0; di < 16; ++di) {
                        int c = di * 8 + t4 * 2;
                        *reinterpret_cast<__nv_bfloat162*>(o0 + c) = z;
                        *reinterpret_cast<__nv_bfloat162*>(o1 + c) = z;
                    }
                }
            }
            return;
        }

        // Load Q[r_glob, h0/h1, 0..127] into registers ONCE!
        uint32_t q_reg[8][4];
        if (q_valid) {
            const __nv_bfloat16* qp0 = Q + (size_t)r_glob * s_qm + (size_t)h0 * s_qh;
            const __nv_bfloat16* qp1 = Q + (size_t)r_glob * s_qm + (size_t)h1 * s_qh;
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

        __shared__ __align__(128) __nv_bfloat16 smK[64][128];
        __shared__ __align__(128) __nv_bfloat16 smV[64][128];

        float acc[16][4];
        #pragma unroll
        for (int di = 0; di < 16; ++di)
            for (int t = 0; t < 4; ++t) acc[di][t] = 0.0f;
        float m_i0 = -1e38f, m_i1 = -1e38f;
        float l_i0 = 0.0f, l_i1 = 0.0f;

        const __nv_bfloat16* rel0 = REL_LG + (size_t)r_glob * s_lg_m + (size_t)h0 * s_lg_h;
        const __nv_bfloat16* rel1 = REL_LG + (size_t)r_glob * s_lg_m + (size_t)h1 * s_lg_h;
        constexpr float LOG2E = 1.4426950408889634f;

        auto stage_kv_shared = [&](int64_t j0, bool is_v) {
            __nv_bfloat16 (*dst)[128] = is_v ? smV : smK;
            const __nv_bfloat16* src_c = is_v ? VC : KC;
            const __nv_bfloat16* src_b = is_v ? VB : KB;
            int64_t sc_r = is_v ? s_vcr : s_kcr;
            int64_t sb_r = is_v ? s_vbr : s_kbr;
            #pragma unroll
            for (int it = 0; it < 16; ++it) {
                int idx = tid + it * 64;
                int r = idx >> 4;
                int c = (idx & 15) << 3;
                int cs = c ^ ((r & 7) << 3);
                int64_t j = j0 + r;
                bool ok = (j < max_hi);
                const __nv_bfloat16* ptr;
                if (!ok) {
                    ptr = src_c;
                } else if (has_blk && j >= L) {
                    ptr = src_b + (size_t)(j - L) * sb_r + c;
                } else {
                    int64_t sl = has_blk ? (j % (int64_t)window) : j;
                    ptr = src_c + (size_t)sl * sc_r + c;
                }
                cp_async_16_z(&dst[r][cs], ptr, ok);
            }
            cp_async_commit();
        };

        auto stage_kv_tree = [&](int64_t j0, int r_tw, int64_t hi_tw, bool is_v) {
            __nv_bfloat16 (*dst)[128] = is_v ? smV : smK;
            const __nv_bfloat16* src_c = is_v ? VC : KC;
            const __nv_bfloat16* src_b = is_v ? VB : KB;
            int64_t sc_r = is_v ? s_vcr : s_kcr;
            int64_t sb_r = is_v ? s_vbr : s_kbr;
            const int32_t* anc_tw = ANC + (size_t)r_tw * s_anc;
            #pragma unroll
            for (int it = 0; it < 16; ++it) {
                int idx = tid + it * 64;
                int r = idx >> 4;
                int c = (idx & 15) << 3;
                int cs = c ^ ((r & 7) << 3);
                int64_t j = j0 + r;
                bool ok = (j < hi_tw);
                const __nv_bfloat16* ptr;
                if (!ok) {
                    ptr = src_c;
                } else if (j >= L) {
                    int64_t d_i = j - L;
                    int64_t a = (int64_t)anc_tw[(d_i < na) ? d_i : (na - 1)];
                    if (has_blk) {
                        ptr = src_b + (size_t)max((int64_t)0, a - L) * sb_r + c;
                    } else {
                        ptr = src_c + (size_t)a * sc_r + c;
                    }
                } else {
                    int64_t sl = has_blk ? (j % (int64_t)window) : j;
                    ptr = src_c + (size_t)sl * sc_r + c;
                }
                cp_async_16_z(&dst[r][cs], ptr, ok);
            }
            cp_async_commit();
        };

        auto compute_qk_softmax = [&](int64_t j0, uint32_t p_reg[4][4], bool& active_tile) {
            active_tile = q_valid && (j0 < row_hi) && (j0 + 64 > row_lo);
            if (!active_tile) return;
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
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smK[kr][o0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smK[kr][o1]);
                    mma_bf16_m16n8k16(sc[ni][0], sc[ni][1], sc[ni][2], sc[ni][3],
                                      q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b1);
                }
            }

            bool need_rel = (q_pos - (j0 + 63) < (int64_t)rel_extent) || (j0 + 64 > L);
            float mt0 = -1e38f, mt1 = -1e38f;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int64_t ja = j0 + ni * 8 + t4 * 2;
                int64_t jb = ja + 1;
                bool oka = (ja >= row_lo && ja < row_hi);
                bool okb = (jb >= row_lo && jb < row_hi);
                float s00 = sc[ni][0] * scale_l2;
                float s01 = sc[ni][1] * scale_l2;
                float s10 = sc[ni][2] * scale_l2;
                float s11 = sc[ni][3] * scale_l2;
                if (need_rel) {
                    if (oka) {
                        int64_t da = (ja >= L) ? (total_kv - 1 - ja) : (q_pos - ja);
                        if (da >= 0 && da < rel_extent) {
                            s00 += __bfloat162float(rel0[da]) * LOG2E;
                            s10 += __bfloat162float(rel1[da]) * LOG2E;
                        }
                    }
                    if (okb) {
                        int64_t db = (jb >= L) ? (total_kv - 1 - jb) : (q_pos - jb);
                        if (db >= 0 && db < rel_extent) {
                            s01 += __bfloat162float(rel0[db]) * LOG2E;
                            s11 += __bfloat162float(rel1[db]) * LOG2E;
                        }
                    }
                }
                sc[ni][0] = oka ? s00 : -1e38f;
                sc[ni][1] = okb ? s01 : -1e38f;
                sc[ni][2] = oka ? s10 : -1e38f;
                sc[ni][3] = okb ? s11 : -1e38f;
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
            m_i0 = mn0;
            m_i1 = mn1;
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                acc[di][0] *= a0; acc[di][1] *= a0;
                acc[di][2] *= a1; acc[di][3] *= a1;
            }
        };

        auto compute_pv = [&](const uint32_t p_reg[4][4]) {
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
        };

        for (int64_t j0 = s_start; j0 < max_hi; j0 += 64) {
            int tree_diff = 0;
            if (j0 + 64 > L) {
                if (tid == 0) {
                    int dflag = 0;
                    for (int tw = 0; tw < 2; ++tw) {
                        int rt = r0 + tw;
                        if (rt < M) {
                            int64_t hi_t = sh_hi[tw];
                            int64_t j_end = min(j0 + 64, hi_t);
                            const int32_t* anc_t = ANC + (size_t)rt * s_anc;
                            for (int64_t j = max(j0, L); j < j_end; ++j) {
                                int64_t di = j - L;
                                if ((int64_t)anc_t[(di < na) ? di : (na - 1)] != j) {
                                    dflag = 1;
                                    break;
                                }
                            }
                        }
                    }
                    sh_diff = dflag;
                }
                __syncthreads();
                tree_diff = sh_diff;
            }

            if (tree_diff == 0) {
                stage_kv_shared(j0, false);
                cp_async_wait<0>();
                __syncthreads();
                stage_kv_shared(j0, true);

                uint32_t p_reg[4][4];
                bool act_t = false;
                compute_qk_softmax(j0, p_reg, act_t);

                cp_async_wait<0>();
                __syncthreads();
                if (act_t) compute_pv(p_reg);
                __syncthreads();
            } else {
                for (int tw = 0; tw < 2; ++tw) {
                    int rt = r0 + tw;
                    if (rt >= M) continue;
                    int64_t hi_t = sh_hi[tw];
                    stage_kv_tree(j0, rt, hi_t, false);
                    cp_async_wait<0>();
                    __syncthreads();
                    stage_kv_tree(j0, rt, hi_t, true);

                    uint32_t p_reg[4][4];
                    bool act_t = false;
                    if (warp == tw) compute_qk_softmax(j0, p_reg, act_t);

                    cp_async_wait<0>();
                    __syncthreads();
                    if (warp == tw && act_t) compute_pv(p_reg);
                    __syncthreads();
                }
            }
        }

        if (!q_valid) return;

        if (ns == 1) {
            float snk0 = __bfloat162float(SNK[(size_t)r_glob * s_sk_m + (size_t)h0 * s_sk_h]) * LOG2E;
            float snk1 = __bfloat162float(SNK[(size_t)r_glob * s_sk_m + (size_t)h1 * s_sk_h]) * LOG2E;
            float mn0 = fmaxf(m_i0, snk0);
            float mn1 = fmaxf(m_i1, snk1);
            float a0 = (m_i0 > -1e30f) ? exp2f(m_i0 - mn0) : 0.0f;
            float a1 = (m_i1 > -1e30f) ? exp2f(m_i1 - mn1) : 0.0f;
            float ln0 = l_i0 * a0 + exp2f(snk0 - mn0);
            float ln1 = l_i1 * a1 + exp2f(snk1 - mn1);
            float inv0 = a0 / ln0;
            float inv1 = a1 / ln1;
            __nv_bfloat16* o0 = OUT + (size_t)r_glob * (Hq * 128) + h0 * 128;
            __nv_bfloat16* o1 = OUT + (size_t)r_glob * (Hq * 128) + h1 * 128;
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                int c = di * 8 + t4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(o0 + c) = __float22bfloat162_rn(make_float2(acc[di][0] * inv0, acc[di][1] * inv0));
                *reinterpret_cast<__nv_bfloat162*>(o1 + c) = __float22bfloat162_rn(make_float2(acc[di][2] * inv1, acc[di][3] * inv1));
            }
        } else {
            size_t sl0 = ((size_t)r_glob * Hq + h0) * ns + s;
            size_t sl1 = ((size_t)r_glob * Hq + h1) * ns + s;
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
    }

    // High-occupancy SM121a native CUDA GQA (REP=3, D=128) multi-lane split-K decode/verify attention!
    // 128 threads = 4 warps = 8 tokens per CTA (each warp owns 2 tokens x 3 Q heads = 6 rows -> ZERO valid1!),
    // BN=32 (16 KB SMEM, ~90 regs -> 5 CTAs/SM = 20 warps/SM = 5x higher occupancy!), 100% bitwise M=1==M=K invariant!
    __global__ __launch_bounds__(128, 4) void rel_sink_attn_rows_multi_rep3_sm121_kernel(
        const __nv_bfloat16* __restrict__ Q,          // [M_tot, Hq, 128]
        const int64_t* __restrict__ kc_ptrs,
        const int64_t* __restrict__ vc_ptrs,
        const int64_t* __restrict__ kb_ptrs,
        const int64_t* __restrict__ vb_ptrs,
        const __nv_bfloat16* __restrict__ REL_LG,     // [M_tot, Hq, rel_extent]
        const __nv_bfloat16* __restrict__ SNK,        // [M_tot, Hq]
        const int64_t* __restrict__ pos_ptrs,
        const int64_t* __restrict__ ctl_ptrs,
        const int64_t* __restrict__ anc_ptrs,
        const int32_t* __restrict__ m_offs,           // [B + 1]
        float* __restrict__ PM,                       // [M_tot * Hq * ns] (unused if ns==1)
        float* __restrict__ PL,                       // [M_tot * Hq * ns]
        float* __restrict__ PACC,                     // [M_tot * Hq * ns, 128]
        __nv_bfloat16* __restrict__ OUT,              // [M_tot, Hq * 128]
        int64_t s_qm, int64_t s_qh,
        int64_t s_kch, int64_t s_kcr, int64_t s_vch, int64_t s_vcr,
        int64_t s_kbh, int64_t s_kbr, int64_t s_vbh, int64_t s_vbr,
        int64_t s_lg_m, int64_t s_lg_h,
        int64_t s_sk_m, int64_t s_sk_h,
        int64_t s_ctl, int64_t s_anc, int na,
        int n_rg_lane, int Hq, int window, bool has_blk, int rel_extent,
        int split_kv, int ns, float scale_l2,
        const int64_t* __restrict__ s_kch_ptrs
    ) {
        int pid0 = blockIdx.x;
        int lane_id = pid0 / n_rg_lane;
        int rg = pid0 - lane_id * n_rg_lane;
        int hk = blockIdx.y;
        int s = blockIdx.z;

        int m0_lane = m_offs[lane_id];
        int M = m_offs[lane_id + 1] - m0_lane;
        int r0 = rg * 8;
        if (r0 >= M) return;

        int tid = threadIdx.x;  // 0..127 (4 warps)
        int warp = tid >> 5;    // 0..3
        int lane = tid & 31;
        int group = lane >> 2;  // 0..7
        int t4 = lane & 3;      // 0..3

        int r_base_w = r0 + warp * 2;
        int tok0_loc = r_base_w + (group >= 3 ? 1 : 0);
        int h0 = hk * 3 + (group - (group >= 3 ? 3 : 0));
        bool valid0 = (group < 6) && (tok0_loc < M);
        int r_glob0 = m0_lane + (valid0 ? tok0_loc : r0);

        int64_t skh = (s_kch_ptrs != nullptr) ? s_kch_ptrs[lane_id] : s_kch;
        int64_t svh = (s_kch_ptrs != nullptr) ? skh : s_vch;
        int64_t sbh_k = (!has_blk && s_kch_ptrs != nullptr) ? skh : s_kbh;
        int64_t sbh_v = (!has_blk && s_kch_ptrs != nullptr) ? skh : s_vbh;
        const __nv_bfloat16* KC = reinterpret_cast<const __nv_bfloat16*>(kc_ptrs[lane_id]) + (size_t)hk * skh;
        const __nv_bfloat16* VC = reinterpret_cast<const __nv_bfloat16*>(vc_ptrs[lane_id]) + (size_t)hk * svh;
        const __nv_bfloat16* KB = reinterpret_cast<const __nv_bfloat16*>(kb_ptrs[lane_id]) + (size_t)hk * sbh_k;
        const __nv_bfloat16* VB = reinterpret_cast<const __nv_bfloat16*>(vb_ptrs[lane_id]) + (size_t)hk * sbh_v;
        const int64_t* POS = reinterpret_cast<const int64_t*>(pos_ptrs[lane_id]);
        const int32_t* CTL = reinterpret_cast<const int32_t*>(ctl_ptrs[lane_id]);
        const int32_t* ANC = reinterpret_cast<const int32_t*>(anc_ptrs[lane_id]);

        int64_t L = (int64_t)CTL[(size_t)r0 * s_ctl + 1];
        int64_t total_kv0 = valid0 ? (int64_t)CTL[(size_t)tok0_loc * s_ctl] : 0LL;
        int64_t q_pos0 = valid0 ? POS[tok0_loc] : 0LL;

        __shared__ int64_t sh_kvlo[8];
        __shared__ int64_t sh_hi[8];
        __shared__ int sh_diff;
        if (tid < 8) {
            int rt = r0 + tid;
            bool tv = (rt < M);
            int64_t tkv = tv ? (int64_t)CTL[(size_t)rt * s_ctl] : 0LL;
            int64_t kv_lo = (window > 0 && tv) ? max((int64_t)0, tkv - (int64_t)window) : 0LL;
            sh_kvlo[tid] = tv ? kv_lo : ((int64_t)1 << 60);
            sh_hi[tid] = tv ? tkv : 0LL;
        }
        __syncthreads();

        int64_t min_kv_lo = sh_kvlo[0];
        #pragma unroll
        for (int tw = 1; tw < 8; ++tw) min_kv_lo = min(min_kv_lo, sh_kvlo[tw]);

        int64_t s_start;
        int64_t row_lo0, row_hi0;
        if (window > 0) {
            int64_t kv_lo0 = valid0 ? max((int64_t)0, total_kv0 - (int64_t)window) : 0LL;
            if (ns == 1) {
                s_start = (min_kv_lo / 32LL) * 32LL;
                row_lo0 = kv_lo0; row_hi0 = total_kv0;
            } else {
                int64_t base = (min_kv_lo / (int64_t)split_kv) * (int64_t)split_kv;
                s_start = base + (int64_t)s * (int64_t)split_kv;
                row_lo0 = max(kv_lo0, s_start);
                row_hi0 = min(total_kv0, s_start + (int64_t)split_kv);
            }
        } else {
            s_start = (int64_t)s * (int64_t)split_kv;
            row_lo0 = s_start;
            row_hi0 = (ns == 1) ? total_kv0 : min(total_kv0, s_start + (int64_t)split_kv);
        }
        if (tid < 8) {
            int rt = r0 + tid;
            bool tv = (rt < M);
            int64_t tkv = sh_hi[tid];
            sh_hi[tid] = tv ? ((ns == 1) ? tkv : min(tkv, s_start + (int64_t)split_kv)) : 0LL;
        }
        __syncthreads();
        int64_t max_hi = sh_hi[0];
        #pragma unroll
        for (int tw = 1; tw < 8; ++tw) max_hi = max(max_hi, sh_hi[tw]);

        if (s_start >= max_hi) {
            if (ns > 1) {
                if (valid0) {
                    size_t sl0 = ((size_t)r_glob0 * Hq + h0) * ns + s;
                    if (t4 == 0) { PM[sl0] = -1e38f; PL[sl0] = 0.0f; }
                    #pragma unroll
                    for (int di = 0; di < 16; ++di) {
                        int c = di * 8 + t4 * 2;
                        *reinterpret_cast<float2*>(PACC + sl0 * 128 + c) = make_float2(0.0f, 0.0f);
                    }
                }
            } else if (valid0) {
                __nv_bfloat162 z = __float22bfloat162_rn(make_float2(0.0f, 0.0f));
                __nv_bfloat16* o0 = OUT + (size_t)r_glob0 * (Hq * 128) + h0 * 128;
                #pragma unroll
                for (int di = 0; di < 16; ++di)
                    *reinterpret_cast<__nv_bfloat162*>(o0 + di * 8 + t4 * 2) = z;
            }
            return;
        }

        // Stage Q[24][128] (8 tokens x 3 heads = 6 KB) into SMEM once -> frees 16 regs, ZERO stack spills!
        __shared__ __align__(128) __nv_bfloat16 smQ[24][128];
        __shared__ __align__(128) __nv_bfloat16 smK[32][128];
        __shared__ __align__(128) __nv_bfloat16 smV[32][128];
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int idx = tid + it * 128;
            int qr = idx >> 4;
            int c = (idx & 15) << 3;
            int tok_q = r0 + (qr / 3);
            int h_q = hk * 3 + (qr % 3);
            bool ok_q = (tok_q < M);
            int cs = c ^ ((qr & 7) << 3);
            const __nv_bfloat16* qp = Q + (size_t)(m0_lane + (ok_q ? tok_q : r0)) * s_qm + (size_t)h_q * s_qh + c;
            cp_async_16_z(&smQ[qr][cs], qp, ok_q);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
        int q_row_sm = (group < 6) ? (warp * 6 + group) : 0;

        float acc[16][2];
        #pragma unroll
        for (int di = 0; di < 16; ++di) { acc[di][0] = 0.0f; acc[di][1] = 0.0f; }
        float m_i0 = -1e38f;
        float l_i0 = 0.0f;

        const __nv_bfloat16* rel0 = REL_LG + (size_t)r_glob0 * s_lg_m + (size_t)h0 * s_lg_h;
        constexpr float LOG2E = 1.4426950408889634f;
        uint32_t win_u = (window > 0) ? (uint32_t)window : 1u;
        uint32_t win_mask = ((win_u & (win_u - 1u)) == 0u) ? (win_u - 1u) : 0u;

        auto stage_kv_shared = [&](int64_t j0, bool is_v) {
            __nv_bfloat16 (*dst)[128] = is_v ? smV : smK;
            const __nv_bfloat16* src_c = is_v ? VC : KC;
            const __nv_bfloat16* src_b = is_v ? VB : KB;
            int64_t sc_r = is_v ? s_vcr : s_kcr;
            int64_t sb_r = is_v ? s_vbr : s_kbr;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int idx = tid + it * 128;
                int r = idx >> 4;
                int c = (idx & 15) << 3;
                int cs = c ^ ((r & 7) << 3);
                int64_t j = j0 + r;
                bool ok = (j < max_hi);
                const __nv_bfloat16* ptr;
                if (!ok) {
                    ptr = src_c;
                } else if (has_blk && j >= L) {
                    ptr = src_b + (size_t)(j - L) * sb_r + c;
                } else {
                    int64_t sl = has_blk ? (int64_t)(win_mask ? ((uint32_t)j & win_mask) : ((uint32_t)j % win_u)) : j;
                    ptr = src_c + (size_t)sl * sc_r + c;
                }
                cp_async_16_z(&dst[r][cs], ptr, ok);
            }
            cp_async_commit();
        };

        auto stage_kv_tree = [&](int64_t j0, int r_tw, int64_t hi_tw, bool is_v) {
            __nv_bfloat16 (*dst)[128] = is_v ? smV : smK;
            const __nv_bfloat16* src_c = is_v ? VC : KC;
            const __nv_bfloat16* src_b = is_v ? VB : KB;
            int64_t sc_r = is_v ? s_vcr : s_kcr;
            int64_t sb_r = is_v ? s_vbr : s_kbr;
            const int32_t* anc_tw = ANC + (size_t)r_tw * s_anc;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int idx = tid + it * 128;
                int r = idx >> 4;
                int c = (idx & 15) << 3;
                int cs = c ^ ((r & 7) << 3);
                int64_t j = j0 + r;
                bool ok = (j < hi_tw);
                const __nv_bfloat16* ptr;
                if (!ok) {
                    ptr = src_c;
                } else if (j >= L) {
                    int64_t d_i = j - L;
                    int64_t a = (int64_t)anc_tw[(d_i < na) ? d_i : (na - 1)];
                    if (has_blk) {
                        ptr = src_b + (size_t)max((int64_t)0, a - L) * sb_r + c;
                    } else {
                        ptr = src_c + (size_t)a * sc_r + c;
                    }
                } else {
                    int64_t sl = has_blk ? (int64_t)(win_mask ? ((uint32_t)j & win_mask) : ((uint32_t)j % win_u)) : j;
                    ptr = src_c + (size_t)sl * sc_r + c;
                }
                cp_async_16_z(&dst[r][cs], ptr, ok);
            }
            cp_async_commit();
        };

        auto compute_qk_softmax = [&](int64_t j0, int only_tok, uint32_t p_reg[2][2], bool& active_tile) {
            bool act0 = valid0 && (only_tok < 0 || tok0_loc == only_tok) && (j0 < row_hi0) && (j0 + 32 > row_lo0);
            active_tile = (__ballot_sync(0xFFFFFFFFu, act0) != 0u);
            if (!active_tile) return;

            float sc[4][2];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) { sc[ni][0] = 0.0f; sc[ni][1] = 0.0f; }

            #pragma unroll 1
            for (int ks = 0; ks < 8; ++ks) {
                int kk0 = ks * 16;
                int kk1 = kk0 + 8;
                int qo0 = (kk0 ^ ((q_row_sm & 7) << 3)) + t4 * 2;
                int qo1 = (kk1 ^ ((q_row_sm & 7) << 3)) + t4 * 2;
                uint32_t qa0 = valid0 ? *reinterpret_cast<const uint32_t*>(&smQ[q_row_sm][qo0]) : 0u;
                uint32_t qa2 = valid0 ? *reinterpret_cast<const uint32_t*>(&smQ[q_row_sm][qo1]) : 0u;
                int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
                int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int kr = ni * 8 + group;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smK[kr][o0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smK[kr][o1]);
                    float d2 = 0.0f, d3 = 0.0f;
                    mma_bf16_m16n8k16(sc[ni][0], sc[ni][1], d2, d3,
                                      qa0, 0u, qa2, 0u, b0, b1);
                }
            }

            bool need_rel0 = act0 && ((q_pos0 - (j0 + 31) < (int64_t)rel_extent) || (j0 + 32 > L));
            float mt0 = -1e38f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int64_t ja = j0 + ni * 8 + t4 * 2;
                int64_t jb = ja + 1;
                bool oka0 = act0 && (ja >= row_lo0 && ja < row_hi0);
                bool okb0 = act0 && (jb >= row_lo0 && jb < row_hi0);
                float s00 = sc[ni][0] * scale_l2;
                float s01 = sc[ni][1] * scale_l2;
                if (need_rel0) {
                    if (oka0) {
                        int64_t da = (ja >= L) ? (total_kv0 - 1 - ja) : (q_pos0 - ja);
                        if (da >= 0 && da < rel_extent) s00 += __bfloat162float(__ldg(&rel0[da])) * LOG2E;
                    }
                    if (okb0) {
                        int64_t db = (jb >= L) ? (total_kv0 - 1 - jb) : (q_pos0 - jb);
                        if (db >= 0 && db < rel_extent) s01 += __bfloat162float(__ldg(&rel0[db])) * LOG2E;
                    }
                }
                sc[ni][0] = oka0 ? s00 : -1e38f;
                sc[ni][1] = okb0 ? s01 : -1e38f;
                mt0 = fmaxf(mt0, fmaxf(sc[ni][0], sc[ni][1]));
            }
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));

            bool rh0 = (mt0 > -1e30f);
            float mn0 = rh0 ? fmaxf(m_i0, mt0) : m_i0;
            float sm0 = (mn0 > -1e30f) ? mn0 : 0.0f;
            float a0 = (rh0 && m_i0 > -1e30f) ? exp2f(m_i0 - sm0) : (rh0 ? 0.0f : 1.0f);

            float ls0 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int n0 = ks * 2, n1 = n0 + 1;
                float p00 = (sc[n0][0] > -1e30f) ? exp2f(sc[n0][0] - sm0) : 0.0f;
                float p01 = (sc[n0][1] > -1e30f) ? exp2f(sc[n0][1] - sm0) : 0.0f;
                float p10 = (sc[n1][0] > -1e30f) ? exp2f(sc[n1][0] - sm0) : 0.0f;
                float p11 = (sc[n1][1] > -1e30f) ? exp2f(sc[n1][1] - sm0) : 0.0f;
                ls0 += p00 + p01 + p10 + p11;
                __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(p00, p01));
                __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(p10, p11));
                p_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&b0);
                p_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
            l_i0 = l_i0 * a0 + ls0;
            m_i0 = mn0;
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                acc[di][0] *= a0; acc[di][1] *= a0;
            }
        };

        auto compute_pv = [&](const uint32_t p_reg[2][2]) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int k0 = ks * 16 + t4 * 2;
                int k1 = k0 + 8;
                int sw0 = k0 & 7;
                int sw1 = (k0 + 1) & 7;
                uint32_t pa0 = p_reg[ks][0];
                uint32_t pa2 = p_reg[ks][1];
                #pragma unroll
                for (int di = 0; di < 16; ++di) {
                    int c_a = ((di ^ sw0) << 3) + group;
                    int c_b = ((di ^ sw1) << 3) + group;
                    __nv_bfloat162 vb0 = __halves2bfloat162(smV[k0][c_a], smV[k0 + 1][c_b]);
                    __nv_bfloat162 vb1 = __halves2bfloat162(smV[k1][c_a], smV[k1 + 1][c_b]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vb0);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&vb1);
                    float d2 = 0.0f, d3 = 0.0f;
                    mma_bf16_m16n8k16(acc[di][0], acc[di][1], d2, d3,
                                      pa0, 0u, pa2, 0u, b0, b1);
                }
            }
        };

        bool k_prefetched = false;
        if (s_start < max_hi && s_start + 32 <= L) {
            stage_kv_shared(s_start, false);
            k_prefetched = true;
        }

        for (int64_t j0 = s_start; j0 < max_hi; j0 += 32) {
            if (k_prefetched) {
                // Zero-extra-SMEM K/V pipeline: K(j0) finishes while PV(j0-32) ends; V(j0) overlaps QK(j0); K(j0+32) overlaps PV(j0)!
                cp_async_wait<0>();
                __syncthreads();
                stage_kv_shared(j0, true);

                uint32_t p_reg[2][2];
                bool act_t = false;
                compute_qk_softmax(j0, -1, p_reg, act_t);

                cp_async_wait<0>();
                __syncthreads();
                int64_t j_nxt = j0 + 32;
                if (j_nxt < max_hi && j_nxt + 32 <= L) {
                    stage_kv_shared(j_nxt, false);
                    k_prefetched = true;
                } else {
                    k_prefetched = false;
                }
                if (act_t) compute_pv(p_reg);
                continue;
            }

            if (j0 > s_start) __syncthreads();
            int tree_diff = 0;
            if (j0 + 32 > L) {
                if (tid == 0) {
                    int dflag = 0;
                    for (int tw = 0; tw < 8 && !dflag; ++tw) {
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
                        }
                    }
                    sh_diff = dflag;
                }
                __syncthreads();
                tree_diff = sh_diff;
            }

            if (tree_diff == 0) {
                stage_kv_shared(j0, false);
                cp_async_wait<0>();
                __syncthreads();
                stage_kv_shared(j0, true);

                uint32_t p_reg[2][2];
                bool act_t = false;
                compute_qk_softmax(j0, -1, p_reg, act_t);

                cp_async_wait<0>();
                __syncthreads();
                if (act_t) compute_pv(p_reg);
                __syncthreads();
            } else {
                for (int tw = 0; tw < 8; ++tw) {
                    int rt = r0 + tw;
                    if (rt >= M) continue;
                    int64_t hi_t = sh_hi[tw];
                    if (j0 >= hi_t) continue;
                    stage_kv_tree(j0, rt, hi_t, false);
                    cp_async_wait<0>();
                    __syncthreads();
                    stage_kv_tree(j0, rt, hi_t, true);

                    uint32_t p_reg[2][2];
                    bool act_t = false;
                    int target_warp = tw >> 1;
                    if (warp == target_warp) compute_qk_softmax(j0, rt, p_reg, act_t);

                    cp_async_wait<0>();
                    __syncthreads();
                    if (warp == target_warp && act_t) compute_pv(p_reg);
                    __syncthreads();
                }
            }
        }

        if (valid0) {
            if (ns == 1) {
                float snk0 = __bfloat162float(SNK[(size_t)r_glob0 * s_sk_m + (size_t)h0 * s_sk_h]) * LOG2E;
                float mn0 = fmaxf(m_i0, snk0);
                float a0 = (m_i0 > -1e30f) ? exp2f(m_i0 - mn0) : 0.0f;
                float ln0 = l_i0 * a0 + exp2f(snk0 - mn0);
                float inv0 = a0 / ln0;
                __nv_bfloat16* o0 = OUT + (size_t)r_glob0 * (Hq * 128) + h0 * 128;
                #pragma unroll
                for (int di = 0; di < 16; ++di) {
                    int c = di * 8 + t4 * 2;
                    *reinterpret_cast<__nv_bfloat162*>(o0 + c) = __float22bfloat162_rn(make_float2(acc[di][0] * inv0, acc[di][1] * inv0));
                }
            } else {
                size_t sl0 = ((size_t)r_glob0 * Hq + h0) * ns + s;
                if (t4 == 0) { PM[sl0] = m_i0; PL[sl0] = l_i0; }
                #pragma unroll
                for (int di = 0; di < 16; ++di) {
                    int c = di * 8 + t4 * 2;
                    *reinterpret_cast<float2*>(PACC + sl0 * 128 + c) = make_float2(acc[di][0], acc[di][1]);
                }
            }
        }
    }

    __global__ void rel_sink_rows_combine_sm121_kernel(
        const float* __restrict__ PM,
        const float* __restrict__ PL,
        const float* __restrict__ PACC,
        const __nv_bfloat16* __restrict__ SNK,
        __nv_bfloat16* __restrict__ OUT,
        int64_t s_sk_m, int64_t s_sk_h,
        int Hq, int ns
    ) {
        int r = blockIdx.x;
        int h = blockIdx.y;
        int d = threadIdx.x;  // 0..127
        size_t base = ((size_t)r * Hq + h) * ns;
        constexpr float LOG2E = 1.4426950408889634f;

        float m_tot = -1e38f;
        float l_tot = 0.0f;
        float acc = 0.0f;
        for (int s = 0; s < ns; ++s) {
            float ms = PM[base + s];
            float ls = PL[base + s];
            if (ms > -1e30f) {
                float a_val = PACC[(base + s) * 128 + d];
                if (m_tot <= -1e30f) {
                    m_tot = ms;
                    l_tot = ls;
                    acc = a_val;
                } else {
                    float mn = fmaxf(m_tot, ms);
                    float a_old = exp2f(m_tot - mn);
                    float a_new = exp2f(ms - mn);
                    l_tot = l_tot * a_old + ls * a_new;
                    acc = acc * a_old + a_val * a_new;
                    m_tot = mn;
                }
            }
        }
        float snk = __bfloat162float(SNK[(size_t)r * s_sk_m + (size_t)h * s_sk_h]) * LOG2E;
        float mn = fmaxf(m_tot, snk);
        float alpha = (m_tot > -1e30f) ? exp2f(m_tot - mn) : 0.0f;
        float l_new = l_tot * alpha + exp2f(snk - mn);
        OUT[(size_t)r * (Hq * 128) + h * 128 + d] = __float2bfloat16(acc * (alpha / l_new));
    }

    // 1-launch fused commit of ALL 48 visits (ks, vs, as, ms + 40 SWA KV rings + optional 8 global KV moves) per slot!
    __global__ void commit_inkling2_all_kernel(
        const int64_t* __restrict__ ks_ptrs, const int64_t* __restrict__ ksc_ptrs,
        const int64_t* __restrict__ vs_ptrs, const int64_t* __restrict__ vsc_ptrs,
        const int64_t* __restrict__ as_ptrs, const int64_t* __restrict__ asc_ptrs,
        const int64_t* __restrict__ ms_ptrs, const int64_t* __restrict__ msc_ptrs,
        const int64_t* __restrict__ kr_ptrs, const int64_t* __restrict__ bk_ptrs,
        const int64_t* __restrict__ vr_ptrs, const int64_t* __restrict__ bv_ptrs,
        const int64_t* __restrict__ gk_ptrs, const int64_t* __restrict__ gv_ptrs,
        const int64_t* __restrict__ g_strides_h,
        const int64_t* __restrict__ cols,    // [S]
        const int64_t* __restrict__ idx,     // [n_keep]
        const int64_t* __restrict__ src,     // [n_keep]
        const int64_t* __restrict__ dst,     // [n_keep]
        int S, int Ck, int H, int Hk, int W, int bk_rows, int D,
        int n_keep, int N_V, int N_SWA, int N_GLB, bool moved
    ) {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y;
        if (y < N_V) {
            if (tid >= Ck) return;
            float* ks = reinterpret_cast<float*>(ks_ptrs[y]);
            const float* ksc = reinterpret_cast<const float*>(ksc_ptrs[y]);
            float* vs = reinterpret_cast<float*>(vs_ptrs[y]);
            const float* vsc = reinterpret_cast<const float*>(vsc_ptrs[y]);
            float vk[4], vv[4];
            for (int j = 0; j < S; ++j) {
                int s = (int)cols[j];
                vk[j] = (s < S) ? ks[(size_t)s * Ck + tid] : ksc[(size_t)(s - S) * Ck + tid];
                vv[j] = (s < S) ? vs[(size_t)s * Ck + tid] : vsc[(size_t)(s - S) * Ck + tid];
            }
            for (int j = 0; j < S; ++j) {
                ks[(size_t)j * Ck + tid] = vk[j];
                vs[(size_t)j * Ck + tid] = vv[j];
            }
        } else if (y < 2 * N_V) {
            if (tid >= H) return;
            int v = y - N_V;
            float* as_ = reinterpret_cast<float*>(as_ptrs[v]);
            const float* asc = reinterpret_cast<const float*>(asc_ptrs[v]);
            float* ms = reinterpret_cast<float*>(ms_ptrs[v]);
            const float* msc = reinterpret_cast<const float*>(msc_ptrs[v]);
            float va[4], vm[4];
            for (int j = 0; j < S; ++j) {
                int s = (int)cols[j];
                va[j] = (s < S) ? as_[(size_t)s * H + tid] : asc[(size_t)(s - S) * H + tid];
                vm[j] = (s < S) ? ms[(size_t)s * H + tid] : msc[(size_t)(s - S) * H + tid];
            }
            for (int j = 0; j < S; ++j) {
                as_[(size_t)j * H + tid] = va[j];
                ms[(size_t)j * H + tid] = vm[j];
            }
        } else if (y < 2 * N_V + N_SWA) {
            int v = y - 2 * N_V;
            int d_vec = D >> 3;
            int total = Hk * n_keep * d_vec;
            if (tid >= total) return;
            int dv = tid % d_vec;
            int rem = tid / d_vec;
            int ni = rem % n_keep;
            int h = rem / n_keep;
            int src_r = (int)idx[ni];
            int dst_r = (int)(dst[ni] % (int64_t)W);
            size_t s_off = ((size_t)h * bk_rows + src_r) * D + (dv << 3);
            size_t d_off = ((size_t)h * W + dst_r) * D + (dv << 3);
            __nv_bfloat16* kr = reinterpret_cast<__nv_bfloat16*>(kr_ptrs[v]);
            const __nv_bfloat16* bk = reinterpret_cast<const __nv_bfloat16*>(bk_ptrs[v]);
            __nv_bfloat16* vr = reinterpret_cast<__nv_bfloat16*>(vr_ptrs[v]);
            const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(bv_ptrs[v]);
            *reinterpret_cast<uint4*>(kr + d_off) = *reinterpret_cast<const uint4*>(bk + s_off);
            *reinterpret_cast<uint4*>(vr + d_off) = *reinterpret_cast<const uint4*>(bv + s_off);
        } else if (moved) {
            int v = y - (2 * N_V + N_SWA);
            if (v >= N_GLB) return;
            int d_vec = D >> 3;
            int total = Hk * d_vec;
            if (tid >= total) return;
            int dv = tid % d_vec;
            int h = tid / d_vec;
            int64_t sh = g_strides_h[v];
            __nv_bfloat16* gk = reinterpret_cast<__nv_bfloat16*>(gk_ptrs[v]) + (size_t)h * sh;
            __nv_bfloat16* gv = reinterpret_cast<__nv_bfloat16*>(gv_ptrs[v]) + (size_t)h * sh;
            uint4 tk[8], tv[8];
            for (int ni = 0; ni < n_keep; ++ni) {
                size_t soff = (size_t)src[ni] * D + (dv << 3);
                tk[ni] = *reinterpret_cast<const uint4*>(gk + soff);
                tv[ni] = *reinterpret_cast<const uint4*>(gv + soff);
            }
            for (int ni = 0; ni < n_keep; ++ni) {
                size_t doff = (size_t)dst[ni] * D + (dv << 3);
                *reinterpret_cast<uint4*>(gk + doff) = tk[ni];
                *reinterpret_cast<uint4*>(gv + doff) = tv[ni];
            }
        }
    }

    // =========================================================================
    // Host entry points
    // =========================================================================

    void quant_nvfp4_rows(torch::Tensor x, torch::Tensor q_out, torch::Tensor sf_out, torch::Tensor row_scale) {
        int M = x.size(0), K = x.size(1);
        if (M == 0) return;
        auto stream = c10::cuda::getCurrentCUDAStream();
        int th = ((K >> 4) <= 128) ? 128 : 256;
        quant_nvfp4_rows_kernel<<<M, th, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            q_out.data_ptr<uint8_t>(), sf_out.data_ptr<uint8_t>(), row_scale.data_ptr<float>(), K
        );
    }

    void quant_mxfp8_rows(torch::Tensor x, torch::Tensor q_out, torch::Tensor sf_out) {
        int M = x.size(0), K = x.size(1);
        if (M == 0) return;
        auto stream = c10::cuda::getCurrentCUDAStream();
        int th = ((K >> 5) <= 64) ? 64 : 128;
        quant_mxfp8_rows_kernel<<<M, th, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            q_out.data_ptr<uint8_t>(), sf_out.data_ptr<uint8_t>(), K
        );
    }

    // FlashInfer NVFP4 prefill prepare: amax + count + layout + coalesced quant_x + warp-scatter + zero_pad
    void fi_nvfp4_prep(
        torch::Tensor x, torch::Tensor topk_idx,
        torch::Tensor amax_buf, double gs_act,
        torch::Tensor w13_outer, torch::Tensor w2_outer,
        torch::Tensor x_q0, torch::Tensor x_sf0,
        torch::Tensor counts, torch::Tensor pos_in_ex,
        torch::Tensor m_indptr, torch::Tensor sf_m_offset,
        torch::Tensor alpha13, torch::Tensor alpha2,
        torch::Tensor a_fp4, torch::Tensor a_sf_swiz,
        torch::Tensor pair_to_dst, torch::Tensor dst_ex_pos,
        int64_t E
    ) {
        int M = x.size(0), K = x.size(1);
        int K_top = topk_idx.size(1);
        int N_pairs = M * K_top;
        auto o13 = (w13_outer.dtype() == torch::kFloat32) ? w13_outer.contiguous().view({-1}) : w13_outer.to(torch::kFloat32).contiguous().view({-1});
        auto o2  = (w2_outer.dtype() == torch::kFloat32)  ? w2_outer.contiguous().view({-1})  : w2_outer.to(torch::kFloat32).contiguous().view({-1});
        auto stream = c10::cuda::getCurrentCUDAStream();

        amax_buf.zero_();
        size_t n_vec = ((size_t)M * K) >> 3;
        int grid_a = (int)std::min<size_t>(512, (n_vec + 255) / 256);
        if (grid_a < 1) grid_a = 1;
        abs_amax_bf16_kernel<<<grid_a, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<uint32_t*>(amax_buf.data_ptr()), n_vec
        );
        counts.zero_();
        fi_count_assign_kernel<<<(N_pairs + 255) / 256, 256, 0, stream>>>(
            topk_idx.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), pos_in_ex.data_ptr<int32_t>(), N_pairs, (int)E
        );
        fi_build_padded_layout_kernel<<<1, 1, 0, stream>>>(
            counts.data_ptr<int32_t>(), o13.data_ptr<float>(), o2.data_ptr<float>(), amax_buf.data_ptr<float>(),
            (float)gs_act, (o13.numel() > 1) ? 1 : 0, (o2.numel() > 1) ? 1 : 0,
            m_indptr.data_ptr<int32_t>(), sf_m_offset.data_ptr<int32_t>(),
            alpha13.data_ptr<float>(), alpha2.data_ptr<float>(), (int)E
        );
        quant_nvfp4_global_rows_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), amax_buf.data_ptr<float>(),
            x_q0.data_ptr<uint8_t>(), x_sf0.data_ptr<uint8_t>(), K
        );
        fi_scatter_nvfp4_swizzled_kernel<<<(N_pairs + 3) / 4, 128, 0, stream>>>(
            x_q0.data_ptr<uint8_t>(), x_sf0.data_ptr<uint8_t>(),
            topk_idx.data_ptr<int32_t>(), pos_in_ex.data_ptr<int32_t>(),
            m_indptr.data_ptr<int32_t>(), sf_m_offset.data_ptr<int32_t>(),
            a_fp4.data_ptr<uint8_t>(), a_sf_swiz.data_ptr<uint8_t>(),
            pair_to_dst.data_ptr<int32_t>(), dst_ex_pos.data_ptr<int32_t>(),
            N_pairs, K_top, (int)E, K
        );
        fi_zero_pad_rows_kernel<<<(int)E, 128, 0, stream>>>(
            counts.data_ptr<int32_t>(), m_indptr.data_ptr<int32_t>(), sf_m_offset.data_ptr<int32_t>(),
            a_fp4.data_ptr<uint8_t>(), a_sf_swiz.data_ptr<uint8_t>(), dst_ex_pos.data_ptr<int32_t>(),
            (int)E, K
        );
    }

    void fi_swiglu_quant_nvfp4(
        torch::Tensor gu, torch::Tensor m_indptr, torch::Tensor sf_m_offset, torch::Tensor dst_ex_pos,
        torch::Tensor act_fp4, torch::Tensor act_sf_swiz,
        int64_t E, double gs_act, double gate_cap, double up_cap, bool interleaved
    ) {
        int cum_cap = gu.size(0);
        int I = gu.size(1) / 2;
        int n_thr = ((I >> 4) * 4 + 31) & ~31;
        int th = std::min(512, std::max(128, n_thr));
        auto stream = c10::cuda::getCurrentCUDAStream();
        if (interleaved) {
            fi_swiglu_quant_nvfp4_swizzled_kernel<true><<<cum_cap, th, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
                m_indptr.data_ptr<int32_t>(), sf_m_offset.data_ptr<int32_t>(), dst_ex_pos.data_ptr<int32_t>(),
                act_fp4.data_ptr<uint8_t>(), act_sf_swiz.data_ptr<uint8_t>(),
                (int)E, I, (float)gs_act, (float)gate_cap, (float)up_cap
            );
        } else {
            fi_swiglu_quant_nvfp4_swizzled_kernel<false><<<cum_cap, th, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
                m_indptr.data_ptr<int32_t>(), sf_m_offset.data_ptr<int32_t>(), dst_ex_pos.data_ptr<int32_t>(),
                act_fp4.data_ptr<uint8_t>(), act_sf_swiz.data_ptr<uint8_t>(),
                (int)E, I, (float)gs_act, (float)gate_cap, (float)up_cap
            );
        }
    }

    torch::Tensor fi_gather_reduce_bf16(
        torch::Tensor down, torch::Tensor pair_to_dst, torch::Tensor topk_w, int64_t M, int64_t K_top
    ) {
        int H = down.size(1);
        auto out = torch::empty({M, H}, down.options());
        auto stream = c10::cuda::getCurrentCUDAStream();
        int th = std::min(512, std::max(128, (((H >> 3) + 31) / 32) * 32));
        fi_gather_reduce_bf16_kernel<<<(int)M, th, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(down.data_ptr()),
            pair_to_dst.data_ptr<int32_t>(),
            topk_w.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            H, (int)K_top
        );
        return out;
    }

    void mx_prefill_prep(
        torch::Tensor x, torch::Tensor topk_idx,
        torch::Tensor x_q0, torch::Tensor x_sf0,
        torch::Tensor counts, torch::Tensor pos_in_ex, torch::Tensor offs,
        torch::Tensor tile_ex, torch::Tensor tile_m0, torch::Tensor tile_m1,
        torch::Tensor tok_s, torch::Tensor pair_to_dst,
        int64_t E, int64_t BM
    ) {
        int M = x.size(0), K = x.size(1);
        int K_top = topk_idx.size(1);
        int N_pairs = M * K_top;
        int MAX_TILES = tile_ex.size(0);
        auto stream = c10::cuda::getCurrentCUDAStream();

        int th_q = ((K >> 5) <= 64) ? 64 : 128;
        quant_mxfp8_rows_kernel<<<M, th_q, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            x_q0.data_ptr<uint8_t>(), x_sf0.data_ptr<uint8_t>(), K
        );
        counts.zero_();
        fi_count_assign_kernel<<<(N_pairs + 255) / 256, 256, 0, stream>>>(
            topk_idx.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), pos_in_ex.data_ptr<int32_t>(), N_pairs, (int)E
        );
        mx_build_tiles_kernel<<<1, 1, 0, stream>>>(
            counts.data_ptr<int32_t>(), offs.data_ptr<int32_t>(),
            tile_ex.data_ptr<int32_t>(), tile_m0.data_ptr<int32_t>(), tile_m1.data_ptr<int32_t>(),
            (int)E, (int)BM, MAX_TILES
        );
        mx_scatter_tok_kernel<<<(N_pairs + 255) / 256, 256, 0, stream>>>(
            topk_idx.data_ptr<int32_t>(), pos_in_ex.data_ptr<int32_t>(), offs.data_ptr<int32_t>(),
            tok_s.data_ptr<int32_t>(), pair_to_dst.data_ptr<int32_t>(), N_pairs, K_top, (int)E
        );
    }

    bool nvfp4_moe_decode_body(
        torch::Tensor x_q, torch::Tensor x_sf, torch::Tensor x_rs,
        torch::Tensor ex_cnt, torch::Tensor ex_tok, torch::Tensor ex_ms,
        torch::Tensor active_ex, torch::Tensor active_n,
        torch::Tensor big_ex, torch::Tensor big_n,
        torch::Tensor w13, torch::Tensor w13_sf, torch::Tensor w13_outer,
        torch::Tensor w2, torch::Tensor w2_sf, torch::Tensor w2_outer,
        torch::Tensor act_bf16, torch::Tensor act_q, torch::Tensor act_sf, torch::Tensor act_rs,
        torch::Tensor down_out, torch::Tensor down_bf16,
        torch::Tensor topk_idx, torch::Tensor topk_w, torch::Tensor out_bf16,
        double gate_cap, double up_cap, bool interleaved
    ) {
        int M = x_q.size(0);
        int E = w13.size(0), I = w13.size(1) / 2, K = x_q.size(1) * 2, H = w2.size(1);
        int CAP = ex_tok.size(1), n_pairs = act_q.size(0), K_top = topk_idx.size(1);
        auto o13 = (w13_outer.dtype() == torch::kFloat32) ? w13_outer.contiguous().view({-1}) : w13_outer.to(torch::kFloat32).contiguous().view({-1});
        auto o2  = (w2_outer.dtype() == torch::kFloat32)  ? w2_outer.contiguous().view({-1})  : w2_outer.to(torch::kFloat32).contiguous().view({-1});
        int o13_s = (o13.numel() > 1) ? 1 : 0, o2_s = (o2.numel() > 1) ? 1 : 0;
        auto stream = c10::cuda::getCurrentCUDAStream();

        bool use_fast = interleaved && K <= 4096 && I <= 4096 && (K % 128) == 0 && (I % 128) == 0 && (H % 16) == 0;
        if (use_fast) {
            int max_active = std::min(E, n_pairs);
            dim3 g1((I + 31) / 32, max_active);
            dim3 g2((H + 63) / 64, max_active);
            int th_q = ((I >> 4) <= 128) ? 128 : 256;
            __nv_bfloat16* dbf = reinterpret_cast<__nv_bfloat16*>(down_bf16.data_ptr());
            size_t row_sm1 = (size_t)((K >> 1) + 16 + (K >> 4));
            size_t row_sm2 = (size_t)((I >> 1) + 16 + (I >> 4));
            size_t smem1_8  = std::max((size_t)8  * row_sm1, (size_t)8  * 128);
            size_t smem1_16 = std::max((size_t)16 * row_sm1, (size_t)16 * 128);
            size_t smem1_32 = std::max((size_t)32 * row_sm1, (size_t)32 * 128);
            size_t smem2_8  = (size_t)8  * row_sm2;
            size_t smem2_16 = (size_t)16 * row_sm2;
            size_t smem2_32 = (size_t)32 * row_sm2;
            bool fuse_q = ((I % 32) == 0) && (gate_cap > 0.0) && (up_cap > 0.0) && (gate_cap * up_cap <= 2000.0);

            // Unified 1-launch big-first expert schedule (eliminates 2-wave drain & serial barrier):
            // M<=8: v3<8, cs>; 9..32: fc1 v3<16, cs> + fc2 v3<16/32, cs>; M>32: v3<32, ldg>
            build_active_ex_kernel<<<1, 1, 0, stream>>>(
                ex_cnt.data_ptr<int32_t>(), active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(), E
            );

            #define LAUNCH_NVFP4_FC1_V3(MC, SW, SMEM) do { \
                if (fuse_q) { \
                    nvfp4_fc1_reg_v3_kernel<MC, SW, true><<<g1, 128, SMEM, stream>>>( \
                        x_q.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(), x_rs.data_ptr<float>(), \
                        ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(), \
                        active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(), \
                        w13.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()), \
                        o13.data_ptr<float>(), o13_s, reinterpret_cast<__nv_bfloat16*>(act_bf16.data_ptr()), \
                        act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), act_rs.data_ptr<float>(), \
                        I, K, CAP, (float)gate_cap, (float)up_cap \
                    ); \
                } else { \
                    nvfp4_fc1_reg_v3_kernel<MC, SW, false><<<g1, 128, SMEM, stream>>>( \
                        x_q.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(), x_rs.data_ptr<float>(), \
                        ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(), \
                        active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(), \
                        w13.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()), \
                        o13.data_ptr<float>(), o13_s, reinterpret_cast<__nv_bfloat16*>(act_bf16.data_ptr()), \
                        act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), act_rs.data_ptr<float>(), \
                        I, K, CAP, (float)gate_cap, (float)up_cap \
                    ); \
                } \
            } while (0)
            #define LAUNCH_NVFP4_FC2_V3(MC, SW, SMEM) \
                nvfp4_fc2_reg_v3_kernel<MC, SW><<<g2, 128, SMEM, stream>>>( \
                    act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), act_rs.data_ptr<float>(), \
                    ex_cnt.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(), \
                    active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(), \
                    w2.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w2_sf.data_ptr()), \
                    o2.data_ptr<float>(), o2_s, dbf, H, I, CAP \
                )

            if (M <= 8 || smem1_16 > 48000) {
                LAUNCH_NVFP4_FC1_V3(8, true, smem1_8);
            } else if (M <= 32 || smem1_32 > 48000) {
                LAUNCH_NVFP4_FC1_V3(16, true, smem1_16);
            } else {
                LAUNCH_NVFP4_FC1_V3(32, false, smem1_32);
            }
            if (!fuse_q) {
                quant_nvfp4_rows_kernel<<<n_pairs, th_q, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(act_bf16.data_ptr()),
                    act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), act_rs.data_ptr<float>(), I
                );
            }
            if (M <= 8 || smem2_16 > 48000) {
                LAUNCH_NVFP4_FC2_V3(8, true, smem2_8);
            } else if (M <= 16 || smem2_32 > 48000) {
                LAUNCH_NVFP4_FC2_V3(16, true, smem2_16);
            } else if (M <= 32) {
                LAUNCH_NVFP4_FC2_V3(32, true, smem2_32);
            } else {
                LAUNCH_NVFP4_FC2_V3(32, false, smem2_32);
            }
            #undef LAUNCH_NVFP4_FC1_V3
            #undef LAUNCH_NVFP4_FC2_V3
            moe_weighted_reduce_bf16_kernel<<<M, 256, 0, stream>>>(
                dbf, topk_idx.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()), H, E, K_top
            );
            return true;
        }

        dim3 g1((I + 63) / 64, E);
        if (interleaved) {
            nvfp4_moe_fc1_decode_sm121_kernel<true><<<g1, 256, 0, stream>>>(
                x_q.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(), x_rs.data_ptr<float>(),
                ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
                w13.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()),
                o13.data_ptr<float>(), o13_s, reinterpret_cast<__nv_bfloat16*>(act_bf16.data_ptr()),
                I, K, CAP, (float)gate_cap, (float)up_cap
            );
        } else {
            nvfp4_moe_fc1_decode_sm121_kernel<false><<<g1, 256, 0, stream>>>(
                x_q.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(), x_rs.data_ptr<float>(),
                ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
                w13.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()),
                o13.data_ptr<float>(), o13_s, reinterpret_cast<__nv_bfloat16*>(act_bf16.data_ptr()),
                I, K, CAP, (float)gate_cap, (float)up_cap
            );
        }
        int th_q = ((I >> 4) <= 128) ? 128 : 256;
        quant_nvfp4_rows_kernel<<<n_pairs, th_q, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(act_bf16.data_ptr()),
            act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), act_rs.data_ptr<float>(), I
        );
        dim3 g2((H + 127) / 128, E);
        nvfp4_moe_fc2_decode_sm121_kernel<<<g2, 256, 0, stream>>>(
            act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), act_rs.data_ptr<float>(),
            ex_cnt.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
            w2.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w2_sf.data_ptr()),
            o2.data_ptr<float>(), o2_s, down_out.data_ptr<float>(), H, I, CAP
        );
        return false;
    }

    bool mxfp8_moe_decode_body(
        torch::Tensor x_q, torch::Tensor x_sf,
        torch::Tensor ex_cnt, torch::Tensor ex_tok, torch::Tensor ex_ms,
        torch::Tensor active_ex, torch::Tensor active_n,
        torch::Tensor big_ex, torch::Tensor big_n,
        torch::Tensor w13, torch::Tensor w13_sf,
        torch::Tensor w2, torch::Tensor w2_sf,
        torch::Tensor act_bf16, torch::Tensor act_q, torch::Tensor act_sf,
        torch::Tensor down_out, torch::Tensor down_bf16,
        torch::Tensor topk_idx, torch::Tensor topk_w, torch::Tensor out_bf16,
        double gate_cap, double up_cap, bool interleaved
    ) {
        int M = x_q.size(0);
        int E = w13.size(0), I = w13.size(1) / 2, K = x_q.size(1), H = w2.size(1);
        int CAP = ex_tok.size(1), n_pairs = act_q.size(0), K_top = topk_idx.size(1);
        int s13_rows = w13_sf.size(1), s13_div = (s13_rows == 2 * I) ? 1 : 32;
        int s2_rows = w2_sf.size(1), s2_div = (s2_rows == H) ? 1 : 32;
        auto stream = c10::cuda::getCurrentCUDAStream();

        bool use_fast = interleaved && K <= 4096 && I <= 4096 && (K % 64) == 0 && (I % 64) == 0 && (H % 16) == 0;
        if (use_fast) {
            int max_active = std::min(E, n_pairs);
            dim3 g1((I + 31) / 32, max_active);
            dim3 g2((H + 63) / 64, max_active);
            int th_q = ((I >> 5) <= 64) ? 64 : 128;
            __nv_bfloat16* dbf = reinterpret_cast<__nv_bfloat16*>(down_bf16.data_ptr());
            size_t smem1_8  = (size_t)8  * (K + (K >> 5));
            size_t smem1_16 = (size_t)16 * (K + (K >> 5));
            size_t smem2_8  = (size_t)8  * (I + (I >> 5));
            size_t smem2_16 = (size_t)16 * (I + (I >> 5));
            // Unified 1-launch big-first expert schedule
            build_active_ex_kernel<<<1, 1, 0, stream>>>(
                ex_cnt.data_ptr<int32_t>(), active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(), E
            );
            if (M <= 8 || smem1_16 > 48000) {
                mxfp8_fc1_reg_v2_kernel<8, true><<<g1, 128, smem1_8, stream>>>(
                    x_q.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(),
                    ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
                    active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(),
                    reinterpret_cast<const uint8_t*>(w13.data_ptr()), reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()),
                    s13_rows, s13_div, reinterpret_cast<__nv_bfloat16*>(act_bf16.data_ptr()),
                    I, K, CAP, (float)gate_cap, (float)up_cap
                );
            } else {
                mxfp8_fc1_reg_v2_kernel<16, true><<<g1, 128, smem1_16, stream>>>(
                    x_q.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(),
                    ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
                    active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(),
                    reinterpret_cast<const uint8_t*>(w13.data_ptr()), reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()),
                    s13_rows, s13_div, reinterpret_cast<__nv_bfloat16*>(act_bf16.data_ptr()),
                    I, K, CAP, (float)gate_cap, (float)up_cap
                );
            }
            quant_mxfp8_rows_kernel<<<n_pairs, th_q, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(act_bf16.data_ptr()),
                act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), I
            );
            if (M <= 8 || smem2_16 > 48000) {
                mxfp8_fc2_reg_v2_kernel<8, true><<<g2, 128, smem2_8, stream>>>(
                    act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(),
                    ex_cnt.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
                    active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(),
                    reinterpret_cast<const uint8_t*>(w2.data_ptr()), reinterpret_cast<const uint8_t*>(w2_sf.data_ptr()),
                    s2_rows, s2_div, dbf, H, I, CAP
                );
            } else {
                mxfp8_fc2_reg_v2_kernel<16, true><<<g2, 128, smem2_16, stream>>>(
                    act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(),
                    ex_cnt.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
                    active_ex.data_ptr<int32_t>(), active_n.data_ptr<int32_t>(),
                    reinterpret_cast<const uint8_t*>(w2.data_ptr()), reinterpret_cast<const uint8_t*>(w2_sf.data_ptr()),
                    s2_rows, s2_div, dbf, H, I, CAP
                );
            }
            moe_weighted_reduce_bf16_kernel<<<M, 256, 0, stream>>>(
                dbf, topk_idx.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()), H, E, K_top
            );
            return true;
        }

        dim3 g1((I + 63) / 64, E);
        if (interleaved) {
            mxfp8_moe_fc1_decode_sm121_kernel<true><<<g1, 256, 0, stream>>>(
                x_q.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(),
                ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
                reinterpret_cast<const uint8_t*>(w13.data_ptr()), reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()),
                s13_rows, s13_div, reinterpret_cast<__nv_bfloat16*>(act_bf16.data_ptr()),
                I, K, CAP, (float)gate_cap, (float)up_cap
            );
        } else {
            mxfp8_moe_fc1_decode_sm121_kernel<false><<<g1, 256, 0, stream>>>(
                x_q.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(),
                ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
                reinterpret_cast<const uint8_t*>(w13.data_ptr()), reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()),
                s13_rows, s13_div, reinterpret_cast<__nv_bfloat16*>(act_bf16.data_ptr()),
                I, K, CAP, (float)gate_cap, (float)up_cap
            );
        }
        int th_q = ((I >> 5) <= 64) ? 64 : 128;
        quant_mxfp8_rows_kernel<<<n_pairs, th_q, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(act_bf16.data_ptr()),
            act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), I
        );
        dim3 g2((H + 127) / 128, E);
        mxfp8_moe_fc2_decode_sm121_kernel<<<g2, 256, 0, stream>>>(
            act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(),
            ex_cnt.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
            reinterpret_cast<const uint8_t*>(w2.data_ptr()), reinterpret_cast<const uint8_t*>(w2_sf.data_ptr()),
            s2_rows, s2_div, down_out.data_ptr<float>(), H, I, CAP
        );
        return false;
    }

    void mxfp8_moe_prefill_body(
        torch::Tensor x_q0, torch::Tensor x_sf0, torch::Tensor tok_s,
        torch::Tensor tile_ex, torch::Tensor tile_m0, torch::Tensor tile_m1,
        torch::Tensor w13, torch::Tensor w13_sf,
        torch::Tensor w2, torch::Tensor w2_sf,
        torch::Tensor act_q, torch::Tensor act_sf,
        torch::Tensor down_bf16,
        double gate_cap, double up_cap, bool interleaved
    ) {
        int I = w13.size(1) / 2, K = x_q0.size(1), H = w2.size(1);
        int n_tiles = tile_ex.size(0);
        int s13_rows = w13_sf.size(1), s13_div = (s13_rows == 2 * I) ? 1 : 32;
        int s2_rows = w2_sf.size(1), s2_div = (s2_rows == H) ? 1 : 32;
        auto stream = c10::cuda::getCurrentCUDAStream();

        constexpr int SMEM_FC1 = 40192;
        constexpr int SMEM_FC2 = 39936;
        static bool smem_init = false;
        if (!smem_init) {
            cudaFuncSetAttribute(mxfp8_moe_fc1_prefill_sm121_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_FC1);
            cudaFuncSetAttribute(mxfp8_moe_fc1_prefill_sm121_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_FC1);
            cudaFuncSetAttribute(mxfp8_moe_fc2_prefill_sm121_kernel,        cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_FC2);
            smem_init = true;
        }

        dim3 g1((I + 63) / 64, n_tiles);
        if (interleaved) {
            mxfp8_moe_fc1_prefill_sm121_kernel<true><<<g1, 256, SMEM_FC1, stream>>>(
                x_q0.data_ptr<uint8_t>(), x_sf0.data_ptr<uint8_t>(), tok_s.data_ptr<int32_t>(),
                reinterpret_cast<const uint8_t*>(w13.data_ptr()), reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()),
                s13_rows, s13_div, tile_ex.data_ptr<int32_t>(), tile_m0.data_ptr<int32_t>(), tile_m1.data_ptr<int32_t>(),
                act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), I, K, (float)gate_cap, (float)up_cap
            );
        } else {
            mxfp8_moe_fc1_prefill_sm121_kernel<false><<<g1, 256, SMEM_FC1, stream>>>(
                x_q0.data_ptr<uint8_t>(), x_sf0.data_ptr<uint8_t>(), tok_s.data_ptr<int32_t>(),
                reinterpret_cast<const uint8_t*>(w13.data_ptr()), reinterpret_cast<const uint8_t*>(w13_sf.data_ptr()),
                s13_rows, s13_div, tile_ex.data_ptr<int32_t>(), tile_m0.data_ptr<int32_t>(), tile_m1.data_ptr<int32_t>(),
                act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(), I, K, (float)gate_cap, (float)up_cap
            );
        }
        dim3 g2((H + 127) / 128, n_tiles);
        mxfp8_moe_fc2_prefill_sm121_kernel<<<g2, 256, SMEM_FC2, stream>>>(
            act_q.data_ptr<uint8_t>(), act_sf.data_ptr<uint8_t>(),
            reinterpret_cast<const uint8_t*>(w2.data_ptr()), reinterpret_cast<const uint8_t*>(w2_sf.data_ptr()),
            s2_rows, s2_div, tile_ex.data_ptr<int32_t>(), tile_m0.data_ptr<int32_t>(), tile_m1.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(down_bf16.data_ptr()), H, I
        );
    }

    torch::Tensor bf16_linear_mma_rows(
        torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor sk_partial,
        bool f32, double softcap
    ) {
        int M = x.size(0), K = x.size(1), N = w.size(0);
        if (M == 0 || N == 0) return out;
        auto xc = (x.dtype() == torch::kBFloat16 && x.is_contiguous()) ? x : x.to(torch::kBFloat16).contiguous();
        auto wc = (w.dtype() == torch::kBFloat16 && w.is_contiguous()) ? w : w.to(torch::kBFloat16).contiguous();
        auto stream = c10::cuda::getCurrentCUDAStream();
        __nv_bfloat16* ob = f32 ? nullptr : reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        float* of = f32 ? out.data_ptr<float>() : nullptr;
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr());
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr());
        float sc = (float)softcap;

        if (K == 64 && M <= 96) {
            int grid = (N + 63) / 64;
            if (M <= 16) bf16_linear_k64_kernel<1><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, sc);
            else if (M <= 32) bf16_linear_k64_kernel<2><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, sc);
            else if (M <= 48) bf16_linear_k64_kernel<3><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, sc);
            else if (M <= 64) bf16_linear_k64_kernel<4><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, sc);
            else if (M <= 80) bf16_linear_k64_kernel<5><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, sc);
            else bf16_linear_k64_kernel<6><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, sc);
            return out;
        }

        if (((N <= 256) || (N <= 512 && of != nullptr && K >= 1024)) && K >= 512 && (K % 64) == 0 && M <= 96) {
            int SK = (N <= 64) ? 16 : ((N <= 128) ? 8 : ((N <= 256) ? 4 : 6));
            if (sk_partial.defined() && sk_partial.numel() >= (int64_t)SK * M * N) {
                float* pp = sk_partial.data_ptr<float>();
                dim3 g_sk((N + 15) / 16, SK);
                if (M <= 16) {
                    bf16_splitk_part_kernel<1><<<g_sk, 64, 0, stream>>>(xp, wp, pp, M, N, K, SK);
                } else if (M <= 32) {
                    bf16_splitk_part_kernel<2><<<g_sk, 64, 0, stream>>>(xp, wp, pp, M, N, K, SK);
                } else if (M <= 48) {
                    bf16_splitk_part_kernel<3><<<g_sk, 64, 0, stream>>>(xp, wp, pp, M, N, K, SK);
                } else if (M <= 64) {
                    bf16_splitk_part_kernel<4><<<g_sk, 64, 0, stream>>>(xp, wp, pp, M, N, K, SK);
                } else if (M <= 80) {
                    bf16_splitk_part_kernel<5><<<g_sk, 64, 0, stream>>>(xp, wp, pp, M, N, K, SK);
                } else {
                    bf16_splitk_part_kernel<6><<<g_sk, 64, 0, stream>>>(xp, wp, pp, M, N, K, SK);
                }
                int MN = M * N;
                bf16_splitk_reduce_kernel<<<(MN + 255) / 256, 256, 0, stream>>>(pp, ob, of, MN, SK, sc);
                return out;
            }
        }

        if (K >= 512 && (K % 64) == 0 && M <= 96) {
            // BN=8 (1 warp = 32 threads) fills all 48 SMs on N=512 routers (64 CTAs vs 32 CTAs for BN=16) with 0-bit parity!
            if (N <= 768 && K >= 1024) {
                int grid = (N + 7) / 8;
                if (M <= 16) bf16_linear_reg_v3_kernel<1, 1, 1><<<grid, 32, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else if (M <= 32) bf16_linear_reg_v3_kernel<2, 1, 1><<<grid, 32, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else if (M <= 48) bf16_linear_reg_v3_kernel<3, 1, 1><<<grid, 32, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else if (M <= 64) bf16_linear_reg_v3_kernel<4, 1, 1><<<grid, 32, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else if (M <= 80) bf16_linear_reg_v3_kernel<5, 1, 1><<<grid, 32, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else bf16_linear_reg_v3_kernel<6, 1, 1><<<grid, 32, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                return out;
            }
            // BN=16 (2 warps = 64 threads) fills all 48 SMs on wk/wv/kk/vv/o_proj (N <= 2304)!
            if (N <= 2304 && K >= 1024) {
                int grid = (N + 15) / 16;
                if (M <= 16) bf16_linear_reg_v3_kernel<1, 1, 2><<<grid, 64, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else if (M <= 32) bf16_linear_reg_v3_kernel<2, 1, 2><<<grid, 64, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else if (M <= 48) bf16_linear_reg_v3_kernel<3, 1, 2><<<grid, 64, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else if (M <= 64) bf16_linear_reg_v3_kernel<4, 1, 2><<<grid, 64, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else if (M <= 80) bf16_linear_reg_v3_kernel<5, 1, 2><<<grid, 64, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else bf16_linear_reg_v3_kernel<6, 1, 2><<<grid, 64, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                return out;
            }
            if (N <= 16384) {
                int grid = (N + 31) / 32;
                if (M <= 16) bf16_linear_reg_v3_kernel<1, 1, 4><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else if (M <= 32) bf16_linear_reg_v3_kernel<2, 1, 4><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else if (M <= 48) bf16_linear_reg_v3_kernel<3, 1, 4><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else if (M <= 64) bf16_linear_reg_v3_kernel<4, 1, 4><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else if (M <= 80) bf16_linear_reg_v3_kernel<5, 1, 4><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                else bf16_linear_reg_v3_kernel<6, 1, 4><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
                return out;
            }
            int grid = (N + 63) / 64;
            if (M <= 16) bf16_linear_reg_v3_kernel<1, 2, 4><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
            else if (M <= 32) bf16_linear_reg_v3_kernel<2, 2, 4><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
            else if (M <= 48) bf16_linear_reg_v3_kernel<3, 2, 4><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
            else if (M <= 64) bf16_linear_reg_v3_kernel<4, 2, 4><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
            else if (M <= 80) bf16_linear_reg_v3_kernel<5, 2, 4><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
            else bf16_linear_reg_v3_kernel<6, 2, 4><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
            return out;
        }

        int grid = (N + 63) / 64;
        if (M <= 16) {
            bf16_linear_mma_rows_sm121_kernel<1, 3><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
        } else if (M <= 32) {
            bf16_linear_mma_rows_sm121_kernel<2, 3><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
        } else if (M <= 48) {
            bf16_linear_mma_rows_sm121_kernel<3, 2><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
        } else if (M <= 64) {
            bf16_linear_mma_rows_sm121_kernel<4, 2><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
        } else if (M <= 80) {
            bf16_linear_mma_rows_sm121_kernel<5, 2><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
        } else {
            bf16_linear_mma_rows_sm121_kernel<6, 2><<<grid, 128, 0, stream>>>(xp, wp, ob, of, M, N, K, sc);
        }
        return out;
    }

    torch::Tensor bf16_linear_reg_v3_test(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t warp_nt) {
        int M = x.size(0), K = x.size(1), N = w.size(0);
        auto xc = (x.dtype() == torch::kBFloat16 && x.is_contiguous()) ? x : x.to(torch::kBFloat16).contiguous();
        auto wc = (w.dtype() == torch::kBFloat16 && w.is_contiguous()) ? w : w.to(torch::kBFloat16).contiguous();
        auto stream = c10::cuda::getCurrentCUDAStream();
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr());
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr());
        if (warp_nt == 1) {
            int grid = (N + 31) / 32;
            if (M <= 16) bf16_linear_reg_v3_kernel<1, 1><<<grid, 128, 0, stream>>>(xp, wp, ob, nullptr, M, N, K, 0.f);
            else if (M <= 32) bf16_linear_reg_v3_kernel<2, 1><<<grid, 128, 0, stream>>>(xp, wp, ob, nullptr, M, N, K, 0.f);
            else if (M <= 48) bf16_linear_reg_v3_kernel<3, 1><<<grid, 128, 0, stream>>>(xp, wp, ob, nullptr, M, N, K, 0.f);
            else bf16_linear_reg_v3_kernel<4, 1><<<grid, 128, 0, stream>>>(xp, wp, ob, nullptr, M, N, K, 0.f);
        } else {
            int grid = (N + 63) / 64;
            if (M <= 16) bf16_linear_reg_v3_kernel<1, 2><<<grid, 128, 0, stream>>>(xp, wp, ob, nullptr, M, N, K, 0.f);
            else if (M <= 32) bf16_linear_reg_v3_kernel<2, 2><<<grid, 128, 0, stream>>>(xp, wp, ob, nullptr, M, N, K, 0.f);
            else if (M <= 48) bf16_linear_reg_v3_kernel<3, 2><<<grid, 128, 0, stream>>>(xp, wp, ob, nullptr, M, N, K, 0.f);
            else bf16_linear_reg_v3_kernel<4, 2><<<grid, 128, 0, stream>>>(xp, wp, ob, nullptr, M, N, K, 0.f);
        }
        return out;
    }

    std::tuple<torch::Tensor, torch::Tensor> quant_fp8_rows(torch::Tensor x) {
        auto xc = x.is_contiguous() ? x : x.contiguous();
        int M = xc.size(0), K = xc.size(1);
        auto q_u8 = torch::empty({M, K}, xc.options().dtype(torch::kUInt8));
        auto sx = torch::empty({M, 1}, xc.options().dtype(torch::kFloat32));
        if (M > 0 && K > 0) {
            auto stream = c10::cuda::getCurrentCUDAStream();
            int th = ((K >> 3) <= 128) ? 128 : 256;
            quant_fp8_rows_kernel<<<M, th, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()),
                q_u8.data_ptr<uint8_t>(), sx.data_ptr<float>(), K
            );
        }
        return {q_u8.view(torch::kFloat8_e4m3fn), sx};
    }

    void dflash2_walk_sampled(
        torch::Tensor ids, torch::Tensor sc, torch::Tensor u,
        torch::Tensor out4, torch::Tensor q_probs, double inv_t
    ) {
        int B = ids.size(0), S = ids.size(1);
        if (B == 0) return;
        auto stream = c10::cuda::getCurrentCUDAStream();
        dflash2_walk_sampled_kernel<<<B, 32, 0, stream>>>(
            ids.data_ptr<int64_t>(), sc.data_ptr<float>(), u.data_ptr<float>(),
            out4.data_ptr<float>(), q_probs.data_ptr<float>(), S, (float)inv_t
        );
    }

    void dflash2_tree_walk(
        torch::Tensor ids, torch::Tensor sc, torch::Tensor u,
        torch::Tensor edge_par, torch::Tensor edge_slot,
        c10::optional<torch::Tensor> noise_keys,
        torch::Tensor out_tok, torch::Tensor out_q, torch::Tensor out_valid_q,
        double inv_t, int64_t S_policy
    ) {
        int B = ids.size(0), S = ids.size(1), E = edge_par.size(0);
        if (B == 0 || E == 0) return;
        auto stream = c10::cuda::getCurrentCUDAStream();
        const int64_t* nk = (noise_keys.has_value() && noise_keys->defined()) ? noise_keys->data_ptr<int64_t>() : nullptr;
        dflash2_tree_walk_kernel<<<B, 32, 0, stream>>>(
            ids.data_ptr<int64_t>(), sc.data_ptr<float>(), u.data_ptr<float>(),
            edge_par.data_ptr<int32_t>(), edge_slot.data_ptr<int32_t>(), nk,
            out_tok.data_ptr<int64_t>(), out_q.data_ptr<float>(), out_valid_q.data_ptr<uint8_t>(),
            S, E, (float)inv_t, S_policy
        );
    }

    torch::Tensor fp8_mma_linear_rows(
        torch::Tensor x, torch::Tensor w_u8, torch::Tensor scale_w, torch::Tensor out,
        bool f32, double softcap
    ) {
        int M = x.size(0), K = x.size(1), N = w_u8.size(0);
        if (M == 0 || N == 0) return out;
        auto xc = x.is_contiguous() ? x : x.contiguous();
        auto wc = w_u8.is_contiguous() ? w_u8 : w_u8.contiguous();
        auto scw = scale_w.is_contiguous() ? scale_w : scale_w.contiguous();
        auto stream = c10::cuda::getCurrentCUDAStream();
        auto x_q = torch::empty({M, K}, xc.options().dtype(torch::kUInt8));
        auto s_x = torch::empty({M}, xc.options().dtype(torch::kFloat32));
        int th_q = ((K >> 3) <= 128) ? 128 : 256;
        quant_fp8_rows_kernel<<<M, th_q, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()),
            x_q.data_ptr<uint8_t>(), s_x.data_ptr<float>(), K
        );
        __nv_bfloat16* ob = f32 ? nullptr : reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        float* of = f32 ? out.data_ptr<float>() : nullptr;
        const uint8_t* xqp = x_q.data_ptr<uint8_t>();
        const float* sxp = s_x.data_ptr<float>();
        const uint8_t* wp = wc.data_ptr<uint8_t>();
        const float* swp = scw.data_ptr<float>();
        float sc = (float)softcap;

        // Zero-barrier full-X + 2-step prefetch for M <= 8 (K <= 5632) and M <= 16 (K <= 2560)
        size_t smem8 = (size_t)8 * (K + 16);
        size_t smem16 = (size_t)16 * (K + 16);
        if (M <= 8 && smem8 <= 46080) {
            if (N <= 2304) {
                fp8_mma_fullx_v5_kernel<8, 1, 2><<<(N + 15) / 16, 64, smem8, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            } else if (N <= 16384) {
                fp8_mma_fullx_v5_kernel<8, 1, 4><<<(N + 31) / 32, 128, smem8, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            } else {
                fp8_mma_fullx_v5_kernel<8, 2, 4><<<(N + 63) / 64, 128, smem8, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            }
            return out;
        }
        if (M <= 16 && smem16 <= 46080) {
            if (N <= 2304) {
                fp8_mma_fullx_v5_kernel<16, 1, 2><<<(N + 15) / 16, 64, smem16, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            } else if (N <= 16384) {
                fp8_mma_fullx_v5_kernel<16, 1, 4><<<(N + 31) / 32, 128, smem16, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            } else {
                fp8_mma_fullx_v5_kernel<16, 2, 4><<<(N + 63) / 64, 128, smem16, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            }
            return out;
        }
        if ((K & 127) == 0) {
            if (N <= 2304) {
                int grid = (N + 15) / 16;
                if (M <= 16) fp8_mma_k128_v5_kernel<1, 1, 2><<<grid, 64, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else if (M <= 32) fp8_mma_k128_v5_kernel<2, 1, 2><<<grid, 64, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else if (M <= 48) fp8_mma_k128_v5_kernel<3, 1, 2><<<grid, 64, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else if (M <= 64) fp8_mma_k128_v5_kernel<4, 1, 2><<<grid, 64, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else if (M <= 80) fp8_mma_k128_v5_kernel<5, 1, 2><<<grid, 64, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else fp8_mma_k128_v5_kernel<6, 1, 2><<<grid, 64, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            } else if (N <= 16384) {
                int grid = (N + 31) / 32;
                if (M <= 16) fp8_mma_k128_v5_kernel<1, 1, 4><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else if (M <= 32) fp8_mma_k128_v5_kernel<2, 1, 4><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else if (M <= 48) fp8_mma_k128_v5_kernel<3, 1, 4><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else if (M <= 64) fp8_mma_k128_v5_kernel<4, 1, 4><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else if (M <= 80) fp8_mma_k128_v5_kernel<5, 1, 4><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else fp8_mma_k128_v5_kernel<6, 1, 4><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            } else {
                int grid = (N + 63) / 64;
                if (M <= 16) fp8_mma_k128_v5_kernel<1, 2, 4><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else if (M <= 32) fp8_mma_k128_v5_kernel<2, 2, 4><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else if (M <= 48) fp8_mma_k128_v5_kernel<3, 2, 4><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else if (M <= 64) fp8_mma_k128_v5_kernel<4, 2, 4><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else if (M <= 80) fp8_mma_k128_v5_kernel<5, 2, 4><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
                else fp8_mma_k128_v5_kernel<6, 2, 4><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            }
            return out;
        }
        if (N <= 16384) {
            int grid = (N + 31) / 32;
            if (M <= 16) fp8_mma_reg_v4_kernel<1, 1><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            else if (M <= 32) fp8_mma_reg_v4_kernel<2, 1><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            else if (M <= 48) fp8_mma_reg_v4_kernel<3, 1><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            else if (M <= 64) fp8_mma_reg_v4_kernel<4, 1><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            else if (M <= 80) fp8_mma_reg_v4_kernel<5, 1><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            else fp8_mma_reg_v4_kernel<6, 1><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
            return out;
        }
        int grid = (N + 63) / 64;
        if (M <= 16) fp8_mma_reg_v4_kernel<1, 2><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
        else if (M <= 32) fp8_mma_reg_v4_kernel<2, 2><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
        else if (M <= 48) fp8_mma_reg_v4_kernel<3, 2><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
        else if (M <= 64) fp8_mma_reg_v4_kernel<4, 2><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
        else if (M <= 80) fp8_mma_reg_v4_kernel<5, 2><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
        else fp8_mma_reg_v4_kernel<6, 2><<<grid, 128, 0, stream>>>(xqp, sxp, wp, swp, ob, of, M, N, K, sc);
        return out;
    }

    torch::Tensor nvfp4_linear_mma_rows(
        torch::Tensor x, torch::Tensor w_q, torch::Tensor w_sf, torch::Tensor w_rs,
        torch::Tensor out, bool f32, double softcap
    ) {
        int M = x.size(0), K = x.size(1), N = w_q.size(0);
        if (M == 0 || N == 0) return out;
        auto xc = x.is_contiguous() ? x : x.contiguous();
        auto stream = c10::cuda::getCurrentCUDAStream();
        auto x_q = torch::empty({M, K / 2}, xc.options().dtype(torch::kUInt8));
        auto x_sf = torch::empty({M, K / 16}, xc.options().dtype(torch::kUInt8));
        auto x_rs = torch::empty({M}, xc.options().dtype(torch::kFloat32));
        int th_q = ((K >> 4) <= 128) ? 128 : 256;
        quant_nvfp4_rows_kernel<<<M, th_q, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()),
            x_q.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(), x_rs.data_ptr<float>(), K
        );
        __nv_bfloat16* ob = f32 ? nullptr : reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        float* of = f32 ? out.data_ptr<float>() : nullptr;
        const uint8_t* xqp = x_q.data_ptr<uint8_t>();
        const uint8_t* xsfp = x_sf.data_ptr<uint8_t>();
        const float* xrsp = x_rs.data_ptr<float>();
        const uint8_t* wqp = w_q.data_ptr<uint8_t>();
        const uint8_t* wsfp = w_sf.data_ptr<uint8_t>();
        const float* wrsp = w_rs.data_ptr<float>();
        float sc = (float)softcap;

        size_t a_st = (size_t)(K >> 1) + 16;
        size_t sf_st = (size_t)(((K >> 4) + 15) & ~15);
        size_t smem8 = 8 * (a_st + sf_st);
        size_t smem16 = 16 * (a_st + sf_st);
        if (M <= 8 && smem8 <= 46080) {
            if (N <= 2304) {
                nvfp4_linear_fullx_v5_kernel<8, 1, 2><<<(N + 15) / 16, 64, smem8, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            } else if (N <= 16384) {
                nvfp4_linear_fullx_v5_kernel<8, 1, 4><<<(N + 31) / 32, 128, smem8, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            } else {
                nvfp4_linear_fullx_v5_kernel<8, 2, 4><<<(N + 63) / 64, 128, smem8, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            }
            return out;
        }
        if (M <= 16 && smem16 <= 46080) {
            if (N <= 2304) {
                nvfp4_linear_fullx_v5_kernel<16, 1, 2><<<(N + 15) / 16, 64, smem16, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            } else if (N <= 16384) {
                nvfp4_linear_fullx_v5_kernel<16, 1, 4><<<(N + 31) / 32, 128, smem16, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            } else {
                nvfp4_linear_fullx_v5_kernel<16, 2, 4><<<(N + 63) / 64, 128, smem16, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            }
            return out;
        }
        if ((K & 255) == 0) {
            if (N <= 2304) {
                int grid = (N + 15) / 16;
                if (M <= 16) nvfp4_linear_k256_v5_kernel<1, 1, 2><<<grid, 64, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else if (M <= 32) nvfp4_linear_k256_v5_kernel<2, 1, 2><<<grid, 64, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else if (M <= 48) nvfp4_linear_k256_v5_kernel<3, 1, 2><<<grid, 64, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else if (M <= 64) nvfp4_linear_k256_v5_kernel<4, 1, 2><<<grid, 64, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else if (M <= 80) nvfp4_linear_k256_v5_kernel<5, 1, 2><<<grid, 64, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else nvfp4_linear_k256_v5_kernel<6, 1, 2><<<grid, 64, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            } else if (N <= 16384) {
                int grid = (N + 31) / 32;
                if (M <= 16) nvfp4_linear_k256_v5_kernel<1, 1, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else if (M <= 32) nvfp4_linear_k256_v5_kernel<2, 1, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else if (M <= 48) nvfp4_linear_k256_v5_kernel<3, 1, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else if (M <= 64) nvfp4_linear_k256_v5_kernel<4, 1, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else if (M <= 80) nvfp4_linear_k256_v5_kernel<5, 1, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else nvfp4_linear_k256_v5_kernel<6, 1, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            } else {
                int grid = (N + 63) / 64;
                if (M <= 16) nvfp4_linear_k256_v5_kernel<1, 2, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else if (M <= 32) nvfp4_linear_k256_v5_kernel<2, 2, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else if (M <= 48) nvfp4_linear_k256_v5_kernel<3, 2, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else if (M <= 64) nvfp4_linear_k256_v5_kernel<4, 2, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else if (M <= 80) nvfp4_linear_k256_v5_kernel<5, 2, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
                else nvfp4_linear_k256_v5_kernel<6, 2, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            }
            return out;
        }
        if (N <= 16384) {
            int grid = (N + 31) / 32;
            if (M <= 16) nvfp4_linear_reg_v4_kernel<1, 1><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            else if (M <= 32) nvfp4_linear_reg_v4_kernel<2, 1><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            else if (M <= 48) nvfp4_linear_reg_v4_kernel<3, 1><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            else if (M <= 64) nvfp4_linear_reg_v4_kernel<4, 1><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            else if (M <= 80) nvfp4_linear_reg_v4_kernel<5, 1><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            else nvfp4_linear_reg_v4_kernel<6, 1><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
            return out;
        }
        int grid = (N + 63) / 64;
        if (M <= 16) nvfp4_linear_reg_v4_kernel<1, 2><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
        else if (M <= 32) nvfp4_linear_reg_v4_kernel<2, 2><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
        else if (M <= 48) nvfp4_linear_reg_v4_kernel<3, 2><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
        else if (M <= 64) nvfp4_linear_reg_v4_kernel<4, 2><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
        else if (M <= 80) nvfp4_linear_reg_v4_kernel<5, 2><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
        else nvfp4_linear_reg_v4_kernel<6, 2><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, ob, of, M, N, K, sc);
        return out;
    }

    std::vector<torch::Tensor> inkling2_route_post_topk8(
        torch::Tensor logits, torch::Tensor bias, double routed_scale
    ) {
        int M = logits.size(0);
        auto lc = logits.is_contiguous() ? logits : logits.contiguous();
        auto bc = (bias.dtype() == torch::kFloat32 && bias.is_contiguous()) ? bias : bias.to(torch::kFloat32).contiguous();
        auto out_idx = torch::empty({M, 8}, lc.options().dtype(torch::kInt32));
        auto out_w = torch::empty({M, 8}, lc.options().dtype(torch::kFloat32));
        if (M > 0) {
            auto stream = c10::cuda::getCurrentCUDAStream();
            inkling2_route_post_topk8_kernel<<<M, 32, 0, stream>>>(
                lc.data_ptr<float>(), bc.data_ptr<float>(),
                out_idx.data_ptr<int32_t>(), out_w.data_ptr<float>(), (float)routed_scale
            );
        }
        return {out_idx, out_w};
    }

    torch::Tensor fp8_linear_mma_rows(
        torch::Tensor x, torch::Tensor w_u8, torch::Tensor scale_w, torch::Tensor out,
        bool f32, double softcap
    ) {
        int M = x.size(0), K = x.size(1), N = w_u8.size(0);
        if (M == 0 || N == 0) return out;
        auto xc = x.is_contiguous() ? x : x.contiguous();
        auto wc = w_u8.is_contiguous() ? w_u8 : w_u8.contiguous();
        auto scw = scale_w.is_contiguous() ? scale_w : scale_w.contiguous();
        auto stream = c10::cuda::getCurrentCUDAStream();
        __nv_bfloat16* ob = f32 ? nullptr : reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        float* of = f32 ? out.data_ptr<float>() : nullptr;
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr());
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(wc.data_ptr());
        const float* swp = scw.data_ptr<float>();
        float sc = (float)softcap;

        if (N <= 2304 && K >= 1024) {
            int grid = (N + 15) / 16;
            if (M <= 16) fp8_linear_reg_v3_kernel<1, 1, 2><<<grid, 64, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
            else if (M <= 32) fp8_linear_reg_v3_kernel<2, 1, 2><<<grid, 64, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
            else if (M <= 48) fp8_linear_reg_v3_kernel<3, 1, 2><<<grid, 64, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
            else if (M <= 64) fp8_linear_reg_v3_kernel<4, 1, 2><<<grid, 64, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
            else if (M <= 80) fp8_linear_reg_v3_kernel<5, 1, 2><<<grid, 64, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
            else fp8_linear_reg_v3_kernel<6, 1, 2><<<grid, 64, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
            return out;
        }
        if (N <= 16384) {
            int grid = (N + 31) / 32;
            if (M <= 16) fp8_linear_reg_v3_kernel<1, 1, 4><<<grid, 128, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
            else if (M <= 32) fp8_linear_reg_v3_kernel<2, 1, 4><<<grid, 128, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
            else if (M <= 48) fp8_linear_reg_v3_kernel<3, 1, 4><<<grid, 128, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
            else if (M <= 64) fp8_linear_reg_v3_kernel<4, 1, 4><<<grid, 128, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
            else if (M <= 80) fp8_linear_reg_v3_kernel<5, 1, 4><<<grid, 128, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
            else fp8_linear_reg_v3_kernel<6, 1, 4><<<grid, 128, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
            return out;
        }
        int grid = (N + 63) / 64;
        if (M <= 16) fp8_linear_reg_v3_kernel<1, 2, 4><<<grid, 128, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
        else if (M <= 32) fp8_linear_reg_v3_kernel<2, 2, 4><<<grid, 128, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
        else if (M <= 48) fp8_linear_reg_v3_kernel<3, 2, 4><<<grid, 128, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
        else if (M <= 64) fp8_linear_reg_v3_kernel<4, 2, 4><<<grid, 128, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
        else if (M <= 80) fp8_linear_reg_v3_kernel<5, 2, 4><<<grid, 128, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
        else fp8_linear_reg_v3_kernel<6, 2, 4><<<grid, 128, 0, stream>>>(xp, wp, swp, ob, of, M, N, K, sc);
        return out;
    }

    torch::Tensor rel_logits_rows_tc(torch::Tensor rh, torch::Tensor rp, torch::Tensor out) {
        int M = rh.size(0), Hq = rh.size(1);
        int E = rp.size(-1);
        if (M == 0) return out;
        auto rhc = (rh.stride(2) == 1 && rh.dtype() == torch::kBFloat16) ? rh : rh.to(torch::kBFloat16).contiguous();
        auto rpc = (rp.stride(-1) == 1 && rp.dtype() == torch::kBFloat16) ? rp : rp.to(torch::kBFloat16).contiguous();
        int64_t s_rph = (rpc.dim() == 2) ? 0 : rpc.stride(0);
        int64_t s_rpr = (rpc.dim() == 2) ? rpc.stride(0) : rpc.stride(1);
        dim3 grid((E + 63) / 64, Hq);
        auto stream = c10::cuda::getCurrentCUDAStream();
        const __nv_bfloat16* rhp = reinterpret_cast<const __nv_bfloat16*>(rhc.data_ptr());
        const __nv_bfloat16* rpp = reinterpret_cast<const __nv_bfloat16*>(rpc.data_ptr());
        __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        if (M <= 16) rel_logits_rows_tc_kernel<1><<<grid, 128, 0, stream>>>(rhp, rpp, op, rhc.stride(0), rhc.stride(1), s_rph, s_rpr, out.stride(0), out.stride(1), M, E);
        else if (M <= 32) rel_logits_rows_tc_kernel<2><<<grid, 128, 0, stream>>>(rhp, rpp, op, rhc.stride(0), rhc.stride(1), s_rph, s_rpr, out.stride(0), out.stride(1), M, E);
        else if (M <= 48) rel_logits_rows_tc_kernel<3><<<grid, 128, 0, stream>>>(rhp, rpp, op, rhc.stride(0), rhc.stride(1), s_rph, s_rpr, out.stride(0), out.stride(1), M, E);
        else if (M <= 64) rel_logits_rows_tc_kernel<4><<<grid, 128, 0, stream>>>(rhp, rpp, op, rhc.stride(0), rhc.stride(1), s_rph, s_rpr, out.stride(0), out.stride(1), M, E);
        else if (M <= 80) rel_logits_rows_tc_kernel<5><<<grid, 128, 0, stream>>>(rhp, rpp, op, rhc.stride(0), rhc.stride(1), s_rph, s_rpr, out.stride(0), out.stride(1), M, E);
        else rel_logits_rows_tc_kernel<6><<<grid, 128, 0, stream>>>(rhp, rpp, op, rhc.stride(0), rhc.stride(1), s_rph, s_rpr, out.stride(0), out.stride(1), M, E);
        return out;
    }

    torch::Tensor sconv_static_multi(
        torch::Tensor x, torch::Tensor w,
        torch::Tensor sec_ptrs, torch::Tensor sc_ptrs, torch::Tensor csrc_ptrs,
        torch::Tensor lane_of_row, torch::Tensor local_row, torch::Tensor row_base, torch::Tensor lane_m,
        double inv_scale, bool write_flag
    ) {
        auto xc = (x.dtype() == torch::kBFloat16 && x.is_contiguous()) ? x : x.to(torch::kBFloat16).contiguous();
        auto wc = (w.dtype() == torch::kBFloat16 && w.is_contiguous()) ? w : w.to(torch::kBFloat16).contiguous();
        int M_tot = xc.size(0), C = xc.size(1);
        auto out = torch::empty({M_tot, C}, xc.options());
        if (M_tot == 0) return out;
        dim3 grid(M_tot, (C + 255) / 256);
        auto stream = c10::cuda::getCurrentCUDAStream();
        sconv_static_multi_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()),
            wc.data_ptr(), wc.dtype() == torch::kFloat32,
            sec_ptrs.data_ptr<int64_t>(), sc_ptrs.data_ptr<int64_t>(), csrc_ptrs.data_ptr<int64_t>(),
            lane_of_row.data_ptr<int32_t>(), local_row.data_ptr<int32_t>(),
            row_base.data_ptr<int32_t>(), lane_m.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            C, (float)inv_scale, write_flag
        );
        return out;
    }

    void sconv_static_multi_kv_norm(
        torch::Tensor xk, torch::Tensor xv, torch::Tensor wk, torch::Tensor wv,
        torch::Tensor ks_sec_ptrs, torch::Tensor ks_sc_ptrs,
        torch::Tensor vs_sec_ptrs, torch::Tensor vs_sc_ptrs,
        torch::Tensor kr_ptrs, torch::Tensor vr_ptrs,
        torch::Tensor bk_ptrs, torch::Tensor bv_ptrs,
        torch::Tensor csrc_ptrs, torch::Tensor slot_ptrs,
        torch::Tensor lane_of_row, torch::Tensor local_row, torch::Tensor row_base, torch::Tensor lane_m,
        int64_t Hk, int64_t W, int64_t bk_rows, double inv_scale, double qk_clip, double eps, bool write_flag
    ) {
        auto xkc = xk.is_contiguous() ? xk : xk.contiguous();
        auto xvc = xv.is_contiguous() ? xv : xv.contiguous();
        auto wkc = wk.is_contiguous() ? wk : wk.contiguous();
        auto wvc = wv.is_contiguous() ? wv : wv.contiguous();
        int M_tot = xkc.size(0);
        if (M_tot == 0) return;
        dim3 grid(M_tot, (int)(2 * Hk));
        auto stream = c10::cuda::getCurrentCUDAStream();
        sconv_static_multi_kv_norm_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xkc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(xvc.data_ptr()),
            wkc.data_ptr(), wkc.dtype() == torch::kFloat32,
            wvc.data_ptr(), wvc.dtype() == torch::kFloat32,
            ks_sec_ptrs.data_ptr<int64_t>(), ks_sc_ptrs.data_ptr<int64_t>(),
            vs_sec_ptrs.data_ptr<int64_t>(), vs_sc_ptrs.data_ptr<int64_t>(),
            kr_ptrs.data_ptr<int64_t>(), vr_ptrs.data_ptr<int64_t>(),
            bk_ptrs.data_ptr<int64_t>(), bv_ptrs.data_ptr<int64_t>(),
            csrc_ptrs.data_ptr<int64_t>(), slot_ptrs.data_ptr<int64_t>(),
            lane_of_row.data_ptr<int32_t>(), local_row.data_ptr<int32_t>(),
            row_base.data_ptr<int32_t>(), lane_m.data_ptr<int32_t>(),
            (int)Hk, (int)W, (int)bk_rows, (float)inv_scale, (float)qk_clip, (float)eps, write_flag
        );
    }

    void sconv_dynamic_multi_kv_norm(
        torch::Tensor xk, torch::Tensor dk, torch::Tensor xv, torch::Tensor dv,
        torch::Tensor sk, torch::Tensor sv,
        torch::Tensor ks_sec_ptrs, torch::Tensor ks_sc_ptrs,
        torch::Tensor vs_sec_ptrs, torch::Tensor vs_sc_ptrs,
        torch::Tensor kc_ptrs, torch::Tensor vc_ptrs,
        torch::Tensor csrc_ptrs, torch::Tensor slot_ptrs,
        torch::Tensor lane_of_row, torch::Tensor local_row, torch::Tensor row_base, torch::Tensor lane_m,
        int64_t Hk, int64_t k_stride_h, c10::optional<torch::Tensor> k_stride_h_ptrs,
        double inv_scale, double qk_clip, double eps, bool write_flag
    ) {
        auto xkc = xk.is_contiguous() ? xk : xk.contiguous();
        auto dkc = dk.is_contiguous() ? dk : dk.contiguous();
        auto xvc = xv.is_contiguous() ? xv : xv.contiguous();
        auto dvc = dv.is_contiguous() ? dv : dv.contiguous();
        int64_t sk_sc = (sk.size(0) == 4) ? sk.stride(1) : sk.stride(0);
        int64_t sk_st = (sk.size(0) == 4) ? sk.stride(0) : sk.stride(1);
        int64_t sv_sc = (sv.size(0) == 4) ? sv.stride(1) : sv.stride(0);
        int64_t sv_st = (sv.size(0) == 4) ? sv.stride(0) : sv.stride(1);
        int M_tot = xkc.size(0);
        if (M_tot == 0) return;
        const int64_t* ksh_p = (k_stride_h_ptrs.has_value() && k_stride_h_ptrs.value().defined())
            ? k_stride_h_ptrs.value().data_ptr<int64_t>() : nullptr;
        dim3 grid(M_tot, (int)(2 * Hk));
        auto stream = c10::cuda::getCurrentCUDAStream();
        sconv_dynamic_multi_kv_norm_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xkc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(dkc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(xvc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(dvc.data_ptr()),
            sk.data_ptr(), sk.dtype() == torch::kFloat32, sk_sc, sk_st,
            sv.data_ptr(), sv.dtype() == torch::kFloat32, sv_sc, sv_st,
            ks_sec_ptrs.data_ptr<int64_t>(), ks_sc_ptrs.data_ptr<int64_t>(),
            vs_sec_ptrs.data_ptr<int64_t>(), vs_sc_ptrs.data_ptr<int64_t>(),
            kc_ptrs.data_ptr<int64_t>(), vc_ptrs.data_ptr<int64_t>(),
            csrc_ptrs.data_ptr<int64_t>(), slot_ptrs.data_ptr<int64_t>(),
            lane_of_row.data_ptr<int32_t>(), local_row.data_ptr<int32_t>(),
            row_base.data_ptr<int32_t>(), lane_m.data_ptr<int32_t>(),
            (int)Hk, k_stride_h, ksh_p, (float)inv_scale, (float)qk_clip, (float)eps, write_flag
        );
    }

    torch::Tensor rel_sink_attn_rows_multi_sm121(
        torch::Tensor qh,
        torch::Tensor kc_ptrs, torch::Tensor vc_ptrs,
        torch::Tensor kb_ptrs, torch::Tensor vb_ptrs,
        torch::Tensor rel_lg, torch::Tensor sinks,
        torch::Tensor pos_ptrs, torch::Tensor ctl_ptrs, torch::Tensor anc_ptrs,
        torch::Tensor m_offs,
        torch::Tensor pm, torch::Tensor pl, torch::Tensor pacc, torch::Tensor out,
        int64_t B, int64_t max_m_lane, int64_t Hk,
        int64_t s_kch, int64_t s_kcr, int64_t s_vch, int64_t s_vcr,
        int64_t s_kbh, int64_t s_kbr, int64_t s_vbh, int64_t s_vbr,
        int64_t s_ctl, int64_t s_anc, int64_t na,
        int64_t window, bool has_blk, int64_t rel_extent,
        int64_t split_kv, int64_t ns, double scale_l2,
        c10::optional<torch::Tensor> s_kch_ptrs
    ) {
        int M_tot = qh.size(0), Hq = qh.size(1);
        if (M_tot == 0) return out;
        auto qc = (qh.stride(2) == 1 && qh.dtype() == torch::kBFloat16) ? qh : qh.to(torch::kBFloat16).contiguous();
        auto sc = (sinks.dtype() == torch::kBFloat16) ? sinks : sinks.to(torch::kBFloat16);
        const int64_t* skh_p = (s_kch_ptrs.has_value() && s_kch_ptrs.value().defined())
            ? s_kch_ptrs.value().data_ptr<int64_t>() : nullptr;
        int rep = Hq / (int)Hk;
        auto stream = c10::cuda::getCurrentCUDAStream();
        if (rep == 3) {
            int n_rg_lane = (int)((max_m_lane + 7) / 8);
            dim3 grid((int)(B * n_rg_lane), (int)Hk, (int)ns);
            rel_sink_attn_rows_multi_rep3_sm121_kernel<<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr()),
                kc_ptrs.data_ptr<int64_t>(), vc_ptrs.data_ptr<int64_t>(),
                kb_ptrs.data_ptr<int64_t>(), vb_ptrs.data_ptr<int64_t>(),
                reinterpret_cast<const __nv_bfloat16*>(rel_lg.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(sc.data_ptr()),
                pos_ptrs.data_ptr<int64_t>(), ctl_ptrs.data_ptr<int64_t>(), anc_ptrs.data_ptr<int64_t>(),
                m_offs.data_ptr<int32_t>(),
                (ns > 1) ? pm.data_ptr<float>() : nullptr,
                (ns > 1) ? pl.data_ptr<float>() : nullptr,
                (ns > 1) ? pacc.data_ptr<float>() : nullptr,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                qc.stride(0), qc.stride(1),
                s_kch, s_kcr, s_vch, s_vcr,
                s_kbh, s_kbr, s_vbh, s_vbr,
                rel_lg.stride(0), rel_lg.stride(1),
                sc.stride(0), sc.stride(1),
                s_ctl, s_anc, (int)na,
                n_rg_lane, Hq, (int)window, has_blk, (int)rel_extent,
                (int)split_kv, (int)ns, (float)scale_l2, skh_p
            );
        } else {
            int n_rg_lane = (int)((max_m_lane + 1) / 2);
            dim3 grid((int)(B * n_rg_lane), (int)Hk, (int)ns);
            rel_sink_attn_rows_multi_sm121_kernel<<<grid, 64, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr()),
                kc_ptrs.data_ptr<int64_t>(), vc_ptrs.data_ptr<int64_t>(),
                kb_ptrs.data_ptr<int64_t>(), vb_ptrs.data_ptr<int64_t>(),
                reinterpret_cast<const __nv_bfloat16*>(rel_lg.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(sc.data_ptr()),
                pos_ptrs.data_ptr<int64_t>(), ctl_ptrs.data_ptr<int64_t>(), anc_ptrs.data_ptr<int64_t>(),
                m_offs.data_ptr<int32_t>(),
                (ns > 1) ? pm.data_ptr<float>() : nullptr,
                (ns > 1) ? pl.data_ptr<float>() : nullptr,
                (ns > 1) ? pacc.data_ptr<float>() : nullptr,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                qc.stride(0), qc.stride(1),
                s_kch, s_kcr, s_vch, s_vcr,
                s_kbh, s_kbr, s_vbh, s_vbr,
                rel_lg.stride(0), rel_lg.stride(1),
                sc.stride(0), sc.stride(1),
                s_ctl, s_anc, (int)na,
                n_rg_lane, Hq, (int)window, has_blk, (int)rel_extent,
                (int)split_kv, (int)ns, (float)scale_l2
            );
        }
        if (ns > 1) {
            dim3 gc(M_tot, Hq);
            rel_sink_rows_combine_sm121_kernel<<<gc, 128, 0, stream>>>(
                pm.data_ptr<float>(), pl.data_ptr<float>(), pacc.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(sc.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                sc.stride(0), sc.stride(1), Hq, (int)ns
            );
        }
        return out;
    }

    void commit_inkling2_all(
        torch::Tensor ks_ptrs, torch::Tensor ksc_ptrs,
        torch::Tensor vs_ptrs, torch::Tensor vsc_ptrs,
        torch::Tensor as_ptrs, torch::Tensor asc_ptrs,
        torch::Tensor ms_ptrs, torch::Tensor msc_ptrs,
        torch::Tensor kr_ptrs, torch::Tensor bk_ptrs,
        torch::Tensor vr_ptrs, torch::Tensor bv_ptrs,
        torch::Tensor gk_ptrs, torch::Tensor gv_ptrs, torch::Tensor g_strides_h,
        torch::Tensor cols, torch::Tensor idx, torch::Tensor src, torch::Tensor dst,
        int64_t S, int64_t Ck, int64_t H, int64_t Hk, int64_t W, int64_t bk_rows, int64_t D,
        int64_t n_keep, bool moved
    ) {
        int N_V = ks_ptrs.size(0);
        int N_SWA = kr_ptrs.size(0);
        int N_GLB = gk_ptrs.size(0);
        int swa_work = (int)(Hk * n_keep * (D >> 3));
        int max_work = std::max(std::max((int)Ck, (int)H), swa_work);
        int gy = 2 * N_V + N_SWA + (moved ? N_GLB : 0);
        dim3 grid((max_work + 255) / 256, gy);
        auto stream = c10::cuda::getCurrentCUDAStream();
        commit_inkling2_all_kernel<<<grid, 256, 0, stream>>>(
            ks_ptrs.data_ptr<int64_t>(), ksc_ptrs.data_ptr<int64_t>(),
            vs_ptrs.data_ptr<int64_t>(), vsc_ptrs.data_ptr<int64_t>(),
            as_ptrs.data_ptr<int64_t>(), asc_ptrs.data_ptr<int64_t>(),
            ms_ptrs.data_ptr<int64_t>(), msc_ptrs.data_ptr<int64_t>(),
            kr_ptrs.data_ptr<int64_t>(), bk_ptrs.data_ptr<int64_t>(),
            vr_ptrs.data_ptr<int64_t>(), bv_ptrs.data_ptr<int64_t>(),
            gk_ptrs.data_ptr<int64_t>(), gv_ptrs.data_ptr<int64_t>(), g_strides_h.data_ptr<int64_t>(),
            cols.data_ptr<int64_t>(), idx.data_ptr<int64_t>(), src.data_ptr<int64_t>(), dst.data_ptr<int64_t>(),
            (int)S, (int)Ck, (int)H, (int)Hk, (int)W, (int)bk_rows, (int)D,
            (int)n_keep, N_V, N_SWA, N_GLB, moved
        );
    }

    torch::Tensor inv_rms_rows(torch::Tensor x, double eps) {
        auto xc = x.is_contiguous() ? x : x.contiguous();
        int M = xc.size(0), H = xc.size(1);
        auto out = torch::empty({M, 1}, xc.options().dtype(torch::kBFloat16));
        if (M == 0) return out;
        auto stream = c10::cuda::getCurrentCUDAStream();
        inv_rms_rows_kernel<<<(M + 3) / 4, 128, 0, stream>>>(
            xc.data_ptr(), xc.dtype() == torch::kFloat32,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, H, (float)eps
        );
        return out;
    }

    std::tuple<torch::Tensor, torch::Tensor> inv_rms_pair(torch::Tensor h, torch::Tensor msg, double eps) {
        auto hc = h.is_contiguous() ? h : h.contiguous();
        auto mc = msg.is_contiguous() ? msg : msg.contiguous();
        int M = hc.size(0), H = hc.size(1);
        auto ih = torch::empty({M, 1}, hc.options().dtype(torch::kBFloat16));
        auto im = torch::empty({M, 1}, hc.options().dtype(torch::kBFloat16));
        if (M == 0) return {ih, im};
        auto stream = c10::cuda::getCurrentCUDAStream();
        inv_rms_pair_kernel<<<(M + 3) / 4, 128, 0, stream>>>(
            hc.data_ptr(), hc.dtype() == torch::kFloat32,
            mc.data_ptr(), mc.dtype() == torch::kFloat32,
            reinterpret_cast<__nv_bfloat16*>(ih.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(im.data_ptr()), M, H, (float)eps
        );
        return {ih, im};
    }

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> inv_rms_quad(
        torch::Tensor h, torch::Tensor qm, torch::Tensor km, torch::Tensor vm, double eps
    ) {
        auto hc = h.is_contiguous() ? h : h.contiguous();
        auto qc = qm.is_contiguous() ? qm : qm.contiguous();
        auto kc = km.is_contiguous() ? km : km.contiguous();
        auto vc = vm.is_contiguous() ? vm : vm.contiguous();
        int M = hc.size(0), H = hc.size(1);
        auto opts = hc.options().dtype(torch::kBFloat16);
        auto ih = torch::empty({M, 1}, opts);
        auto iq = torch::empty({M, 1}, opts);
        auto ik = torch::empty({M, 1}, opts);
        auto iv = torch::empty({M, 1}, opts);
        if (M == 0) return {ih, iq, ik, iv};
        auto stream = c10::cuda::getCurrentCUDAStream();
        inv_rms_quad_kernel<<<(M + 3) / 4, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(ih.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(iq.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(ik.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(iv.data_ptr()),
            M, H, (float)eps
        );
        return {ih, iq, ik, iv};
    }

    torch::Tensor fused_lat_msg_mix_rms_mma(
        torch::Tensor h, torch::Tensor msg, torch::Tensor lat, torch::Tensor fg_w,
        c10::optional<torch::Tensor> norm_w, double eps, bool out_bf16
    ) {
        auto hc = h.is_contiguous() ? h : h.contiguous();
        auto mc = msg.is_contiguous() ? msg : msg.contiguous();
        auto lc = lat.is_contiguous() ? lat : lat.contiguous();
        auto fc = fg_w.is_contiguous() ? fg_w : fg_w.contiguous();
        int M = hc.size(0), H = hc.size(1);
        auto out = torch::empty({M, H}, hc.options().dtype(torch::kBFloat16));
        if (M == 0) return out_bf16 ? out : out.to(torch::kFloat32);
        bool has_nw = norm_w.has_value() && norm_w.value().defined();
        torch::Tensor inv_buf;
        float* inv_ptr = nullptr;
        if (has_nw) {
            inv_buf = torch::empty({M}, hc.options().dtype(torch::kFloat32));
            inv_ptr = inv_buf.data_ptr<float>();
        }
        auto stream = c10::cuda::getCurrentCUDAStream();
        if (has_nw && M >= 128 && H <= 2560 && (H & 63) == 0) {
            int smem_bytes = 18688 + 16 * H * 2;
            static int max_1pass_smem = 0;
            if (smem_bytes > max_1pass_smem) {
                cudaFuncSetAttribute(fused_lat_msg_mix_rms_1pass_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
                max_1pass_smem = smem_bytes;
            }
            auto nwc = norm_w.value().is_contiguous() ? norm_w.value() : norm_w.value().contiguous();
            fused_lat_msg_mix_rms_1pass_kernel<<<(M + 15) / 16, 128, smem_bytes, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(mc.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(fc.data_ptr()),
                nwc.data_ptr(), nwc.dtype() == torch::kFloat32,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                M, H, (float)eps
            );
            return out_bf16 ? out : out.to(torch::kFloat32);
        }
        fused_lat_msg_mix_sq_mma_kernel<<<(M + 31) / 32, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(mc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(fc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            inv_ptr, has_nw,
            M, H, (float)eps
        );
        if (has_nw) {
            auto nwc = norm_w.value().is_contiguous() ? norm_w.value() : norm_w.value().contiguous();
            rms_scale_inplace_bf16_kernel<<<(M + 3) / 4, 128, 0, stream>>>(
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                inv_ptr, nwc.data_ptr(), nwc.dtype() == torch::kFloat32, M, H
            );
        }
        return out_bf16 ? out : out.to(torch::kFloat32);
    }

    torch::Tensor rel_sink_attn_chunk_sm121(
        torch::Tensor qh, torch::Tensor k_vis, torch::Tensor v_vis,
        torch::Tensor rel_h, torch::Tensor rel_proj, torch::Tensor sinks,
        torch::Tensor q_pos, int64_t kv_start, int64_t window, int64_t rel_extent,
        double scale_l2,
        c10::optional<torch::Tensor> o_pre,
        c10::optional<torch::Tensor> lse_pre,
        c10::optional<torch::Tensor> gate,
        c10::optional<torch::Tensor> amax_out
    ) {
        auto qc = (qh.dtype() == torch::kBFloat16 && qh.stride(2) == 1) ? qh : qh.to(torch::kBFloat16).contiguous();
        auto kc = (k_vis.dtype() == torch::kBFloat16 && k_vis.stride(2) == 1) ? k_vis : k_vis.to(torch::kBFloat16).contiguous();
        auto vc = (v_vis.dtype() == torch::kBFloat16 && v_vis.stride(2) == 1) ? v_vis : v_vis.to(torch::kBFloat16).contiguous();
        auto rhc = (rel_h.dtype() == torch::kBFloat16 && rel_h.stride(2) == 1) ? rel_h : rel_h.to(torch::kBFloat16).contiguous();
        auto rpc = (rel_proj.dtype() == torch::kBFloat16 && rel_proj.stride(-1) == 1) ? rel_proj : rel_proj.to(torch::kBFloat16).contiguous();
        auto sc = (sinks.dtype() == torch::kBFloat16) ? sinks : sinks.to(torch::kBFloat16);
        auto pc = (q_pos.dtype() == torch::kInt32 && q_pos.is_contiguous()) ? q_pos : q_pos.to(torch::kInt32).contiguous();

        torch::Tensor opc, lsc, gc;
        const __nv_bfloat16* op_ptr = nullptr;
        const float* ls_ptr = nullptr;
        const __nv_bfloat16* g_ptr = nullptr;
        uint32_t* amax_ptr = nullptr;
        int64_t s_opm = 0, s_oph = 0, s_lsm = 0, s_lsh = 0, s_gm = 0;
        if (o_pre.has_value() && o_pre.value().defined() && lse_pre.has_value() && lse_pre.value().defined()) {
            opc = (o_pre.value().dtype() == torch::kBFloat16 && o_pre.value().stride(2) == 1)
                ? o_pre.value() : o_pre.value().to(torch::kBFloat16).contiguous();
            lsc = (lse_pre.value().dtype() == torch::kFloat32) ? lse_pre.value() : lse_pre.value().to(torch::kFloat32);
            op_ptr = reinterpret_cast<const __nv_bfloat16*>(opc.data_ptr());
            ls_ptr = lsc.data_ptr<float>();
            s_opm = opc.stride(0); s_oph = opc.stride(1);
            s_lsm = lsc.stride(0); s_lsh = lsc.stride(1);
        }
        if (gate.has_value() && gate.value().defined()) {
            gc = (gate.value().dtype() == torch::kBFloat16 && gate.value().stride(1) == 1)
                ? gate.value() : gate.value().to(torch::kBFloat16).contiguous();
            g_ptr = reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr());
            s_gm = gc.stride(0);
        }
        if (amax_out.has_value() && amax_out.value().defined()) {
            amax_out.value().zero_();
            amax_ptr = reinterpret_cast<uint32_t*>(amax_out.value().data_ptr());
        }

        int M = qc.size(0), Hq = qc.size(1);
        int Hk = kc.size(0), kv_len = kc.size(1);
        int rep = Hq / Hk;
        int64_t s_rph = (rpc.dim() == 2) ? 0 : rpc.stride(0);
        int64_t s_rpr = (rpc.dim() == 2) ? rpc.stride(0) : rpc.stride(1);

        auto out = torch::empty({M, Hq * 128}, qc.options());
        if (M == 0) return out;
        auto stream = c10::cuda::getCurrentCUDAStream();
        dim3 grid((M + 63) / 64, Hq);
        rel_sink_attn_chunk_sm121_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(rhc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(rpc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(sc.data_ptr()),
            pc.data_ptr<int32_t>(),
            op_ptr, ls_ptr, g_ptr, amax_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            qc.stride(0), qc.stride(1),
            kc.stride(0), kc.stride(1),
            vc.stride(0), vc.stride(1),
            rhc.stride(0), rhc.stride(1),
            s_rph, s_rpr,
            sc.stride(0), sc.stride(1),
            s_opm, s_oph, s_lsm, s_lsh, s_gm,
            M, kv_len, (int)kv_start, Hq, rep, (int)window, (int)rel_extent, (float)scale_l2
        );
        return out;
    }

    std::tuple<torch::Tensor, torch::Tensor> sconv_static_kv_norm_chunk(
        torch::Tensor xk, torch::Tensor xv,
        torch::Tensor wk, torch::Tensor wv,
        torch::Tensor ks_sec, torch::Tensor vs_sec,
        torch::Tensor k_ring, torch::Tensor v_ring,
        int64_t L, int64_t W,
        double inv_scale, double qk_clip, double eps
    ) {
        auto xkc = (xk.dtype() == torch::kBFloat16 && xk.stride(1) == 1) ? xk : xk.to(torch::kBFloat16).contiguous();
        auto xvc = (xv.dtype() == torch::kBFloat16 && xv.stride(1) == 1) ? xv : xv.to(torch::kBFloat16).contiguous();
        auto wkc = (wk.dtype() == torch::kBFloat16 && wk.is_contiguous()) ? wk : wk.to(torch::kBFloat16).contiguous();
        auto wvc = (wv.dtype() == torch::kBFloat16 && wv.is_contiguous()) ? wv : wv.to(torch::kBFloat16).contiguous();
        int M = xkc.size(0), Ck = xkc.size(1);
        int Hk = Ck / 128;
        int past_lo = std::max<int>(0, (int)L - ((int)W - 1));
        int n_past = (int)L - past_lo;
        auto k_vis = torch::empty({Hk, n_past + M, 128}, xkc.options());
        auto v_vis = torch::empty({Hk, n_past + M, 128}, xvc.options());
        if (M == 0) return {k_vis, v_vis};
        auto stream = c10::cuda::getCurrentCUDAStream();
        if (n_past > 0) {
            dim3 gp(n_past, Hk);
            copy_swa_ring_past_kernel<<<gp, 32, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(k_ring.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(v_ring.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(k_vis.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(v_vis.data_ptr()),
                k_ring.stride(0), v_ring.stride(0), k_vis.stride(0), v_vis.stride(0),
                past_lo, n_past, (int)W
            );
        }
        dim3 gm(M, Hk);
        sconv_static_kv_norm_chunk_kernel<<<gm, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xkc.data_ptr()), xkc.stride(0),
            reinterpret_cast<const __nv_bfloat16*>(xvc.data_ptr()), xvc.stride(0),
            reinterpret_cast<const __nv_bfloat16*>(wkc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(wvc.data_ptr()),
            ks_sec.data_ptr<float>(), vs_sec.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(k_vis.data_ptr()), k_vis.stride(0),
            reinterpret_cast<__nv_bfloat16*>(v_vis.data_ptr()), v_vis.stride(0),
            reinterpret_cast<__nv_bfloat16*>(k_ring.data_ptr()), k_ring.stride(0),
            reinterpret_cast<__nv_bfloat16*>(v_ring.data_ptr()), v_ring.stride(0),
            M, Hk, (int)L, n_past, (int)W, (float)inv_scale, (float)qk_clip, (float)eps
        );
        dim3 gu((Ck + 255) / 256, 2);
        update_sconv3_pair_kernel<<<gu, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xkc.data_ptr()), xkc.stride(0), ks_sec.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(xvc.data_ptr()), xvc.stride(0), vs_sec.data_ptr<float>(),
            M, Ck
        );
        return {k_vis, v_vis};
    }

    void sconv_dynamic_kv_norm_chunk(
        torch::Tensor xk, torch::Tensor dk, torch::Tensor xv, torch::Tensor dv,
        torch::Tensor sk, torch::Tensor sv,
        torch::Tensor ks_sec, torch::Tensor vs_sec,
        torch::Tensor k_cache, torch::Tensor v_cache,
        int64_t L, double inv_scale, double qk_clip, double eps
    ) {
        auto xkc = (xk.dtype() == torch::kBFloat16 && xk.stride(1) == 1) ? xk : xk.to(torch::kBFloat16).contiguous();
        auto dkc = (dk.dtype() == torch::kBFloat16 && dk.stride(1) == 1) ? dk : dk.to(torch::kBFloat16).contiguous();
        auto xvc = (xv.dtype() == torch::kBFloat16 && xv.stride(1) == 1) ? xv : xv.to(torch::kBFloat16).contiguous();
        auto dvc = (dv.dtype() == torch::kBFloat16 && dv.stride(1) == 1) ? dv : dv.to(torch::kBFloat16).contiguous();
        int M = xkc.size(0), Ck = xkc.size(1);
        int Hk = Ck / 128;
        if (M == 0) return;
        auto skc = (sk.dtype() == torch::kBFloat16) ? sk : sk.to(torch::kBFloat16);
        auto svc = (sv.dtype() == torch::kBFloat16) ? sv : sv.to(torch::kBFloat16);
        int64_t s_sk_c = (skc.size(0) == 4) ? skc.stride(1) : skc.stride(0);
        int64_t s_sk_t = (skc.size(0) == 4) ? skc.stride(0) : skc.stride(1);
        int64_t s_sv_c = (svc.size(0) == 4) ? svc.stride(1) : svc.stride(0);
        int64_t s_sv_t = (svc.size(0) == 4) ? svc.stride(0) : svc.stride(1);
        auto stream = c10::cuda::getCurrentCUDAStream();
        dim3 gm(M, Hk);
        sconv_dynamic_kv_norm_chunk_kernel<<<gm, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xkc.data_ptr()), xkc.stride(0),
            reinterpret_cast<const __nv_bfloat16*>(dkc.data_ptr()), dkc.stride(0),
            reinterpret_cast<const __nv_bfloat16*>(xvc.data_ptr()), xvc.stride(0),
            reinterpret_cast<const __nv_bfloat16*>(dvc.data_ptr()), dvc.stride(0),
            reinterpret_cast<const __nv_bfloat16*>(skc.data_ptr()), s_sk_c, s_sk_t,
            reinterpret_cast<const __nv_bfloat16*>(svc.data_ptr()), s_sv_c, s_sv_t,
            ks_sec.data_ptr<float>(), vs_sec.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(k_cache.data_ptr()), k_cache.stride(0),
            reinterpret_cast<__nv_bfloat16*>(v_cache.data_ptr()), v_cache.stride(0),
            M, Hk, (int)L, (float)inv_scale, (float)qk_clip, (float)eps
        );
        dim3 gu((Ck + 255) / 256, 2);
        update_sconv3_pair_kernel<<<gu, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xkc.data_ptr()), xkc.stride(0), ks_sec.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(xvc.data_ptr()), xvc.stride(0), vs_sec.data_ptr<float>(),
            M, Ck
        );
    }

    torch::Tensor sconv_static_chunk_vec8_add(
        torch::Tensor x, torch::Tensor state, torch::Tensor w, double inv_scale,
        c10::optional<torch::Tensor> carry, bool out_bf16
    ) {
        auto xc = (x.dtype() == torch::kBFloat16 && x.is_contiguous()) ? x : x.to(torch::kBFloat16).contiguous();
        auto wc = (w.dtype() == torch::kBFloat16 && w.is_contiguous()) ? w : w.to(torch::kBFloat16).contiguous();
        int M = xc.size(0), C = xc.size(1);
        auto out = torch::empty({M, C}, xc.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
        if (M == 0) return out;
        auto stream = c10::cuda::getCurrentCUDAStream();
        int n_vec = C >> 3;
        dim3 g((M + 7) / 8, (n_vec + 127) / 128);
        bool has_c = carry.has_value() && carry.value().defined();
        if (!has_c) {
            if (out_bf16) {
                sconv_static_chunk_vec8_add_kernel<false, false, true><<<g, 128, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()), state.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()), nullptr, out.data_ptr(), M, C, (float)inv_scale
                );
            } else {
                sconv_static_chunk_vec8_add_kernel<false, false, false><<<g, 128, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()), state.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()), nullptr, out.data_ptr(), M, C, (float)inv_scale
                );
            }
        } else {
            auto cc = carry.value().is_contiguous() ? carry.value() : carry.value().contiguous();
            bool cf32 = (cc.dtype() == torch::kFloat32);
            if (cf32 && out_bf16) {
                sconv_static_chunk_vec8_add_kernel<true, true, true><<<g, 128, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()), state.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()), cc.data_ptr(), out.data_ptr(), M, C, (float)inv_scale
                );
            } else if (cf32 && !out_bf16) {
                sconv_static_chunk_vec8_add_kernel<true, true, false><<<g, 128, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()), state.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()), cc.data_ptr(), out.data_ptr(), M, C, (float)inv_scale
                );
            } else if (!cf32 && out_bf16) {
                sconv_static_chunk_vec8_add_kernel<true, false, true><<<g, 128, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()), state.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()), cc.data_ptr(), out.data_ptr(), M, C, (float)inv_scale
                );
            } else {
                sconv_static_chunk_vec8_add_kernel<true, false, false><<<g, 128, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()), state.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()), cc.data_ptr(), out.data_ptr(), M, C, (float)inv_scale
                );
            }
        }
        dim3 gu((C + 255) / 256, 1);
        update_sconv3_pair_kernel<<<gu, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()), xc.stride(0), state.data_ptr<float>(),
            nullptr, 0, nullptr,
            M, C
        );
        return out;
    }

    torch::Tensor sconv_static_chunk_vec8(
        torch::Tensor x, torch::Tensor state, torch::Tensor w, double inv_scale
    ) {
        return sconv_static_chunk_vec8_add(x, state, w, inv_scale, c10::nullopt, true);
    }

    torch::Tensor pass_reset_messages_chunk(
        torch::Tensor prev_vals, torch::Tensor weights, int64_t L_loop
    ) {
        auto pvc = (prev_vals.dtype() == torch::kFloat32 && prev_vals.is_contiguous())
            ? prev_vals : prev_vals.to(torch::kFloat32).contiguous();
        auto wc = (weights.dtype() == torch::kFloat32 && weights.is_contiguous())
            ? weights : weights.to(torch::kFloat32).contiguous();
        int M = pvc.size(0), K = pvc.size(1), H = pvc.size(2);
        int Q = wc.size(1);
        auto out = torch::empty({(int)L_loop, 4, M, H}, pvc.options().dtype(torch::kBFloat16));
        if (M == 0) return out;
        auto stream = c10::cuda::getCurrentCUDAStream();
        pass_reset_messages_chunk_kernel<<<M, 256, 0, stream>>>(
            pvc.data_ptr<float>(), wc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            M, K, Q, H
        );
        return out;
    }

    void nvfp4_scales_from_amax_buf(
        torch::Tensor amax_buf, torch::Tensor inv_gs_b,
        torch::Tensor gs_a_out, torch::Tensor alpha_out
    ) {
        auto stream = c10::cuda::getCurrentCUDAStream();
        nvfp4_scales_from_amax_kernel<<<1, 1, 0, stream>>>(
            amax_buf.data_ptr<float>(), inv_gs_b.data_ptr<float>(),
            gs_a_out.data_ptr<float>(), alpha_out.data_ptr<float>()
        );
    }

    void nvfp4_scales_from_bf16(
        torch::Tensor x, torch::Tensor inv_gs_b,
        torch::Tensor amax_buf, torch::Tensor gs_a_out, torch::Tensor alpha_out
    ) {
        auto xc = x.is_contiguous() ? x : x.contiguous();
        size_t n_vec = (size_t)xc.numel() >> 3;
        auto stream = c10::cuda::getCurrentCUDAStream();
        amax_buf.zero_();
        int grid_a = (int)std::min<size_t>(512, (n_vec + 255) / 256);
        if (grid_a < 1) grid_a = 1;
        abs_amax_bf16_kernel<<<grid_a, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()),
            reinterpret_cast<uint32_t*>(amax_buf.data_ptr()), n_vec
        );
        nvfp4_scales_from_amax_kernel<<<1, 1, 0, stream>>>(
            amax_buf.data_ptr<float>(), inv_gs_b.data_ptr<float>(),
            gs_a_out.data_ptr<float>(), alpha_out.data_ptr<float>()
        );
    }

    torch::Tensor msg_mix_rms_vec8(
        torch::Tensor h, torch::Tensor msg, torch::Tensor fg,
        c10::optional<torch::Tensor> norm_w, double eps, bool out_bf16
    ) {
        auto hc = h.is_contiguous() ? h : h.contiguous();
        auto mc = msg.is_contiguous() ? msg : msg.contiguous();
        auto fc = fg.is_contiguous() ? fg : fg.contiguous();
        int M = hc.size(0), H = hc.size(1);
        auto out = torch::empty({M, H}, hc.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
        if (M == 0) return out;
        bool has_nw = norm_w.has_value() && norm_w.value().defined();
        torch::Tensor nwc;
        const void* nwp = nullptr;
        bool nw_f32 = false;
        if (has_nw) {
            nwc = norm_w.value().is_contiguous() ? norm_w.value() : norm_w.value().contiguous();
            nwp = nwc.data_ptr();
            nw_f32 = (nwc.dtype() == torch::kFloat32);
        }
        auto stream = c10::cuda::getCurrentCUDAStream();
        msg_mix_rms_vec8_kernel<<<M, 128, 0, stream>>>(
            hc.data_ptr(), hc.dtype() == torch::kFloat32,
            mc.data_ptr(), mc.dtype() == torch::kFloat32,
            fc.data_ptr(), fc.dtype() == torch::kFloat32,
            nwp, has_nw, nw_f32,
            out.data_ptr(), out_bf16,
            H, (float)eps
        );
        return out;
    }

    void commit_sconv1(torch::Tensor sec, torch::Tensor sc, torch::Tensor cols) {
        int S = sec.size(0), C = sec.size(1);
        TORCH_CHECK(S <= 4, "commit_sconv1 supports S <= 4");
        auto stream = c10::cuda::getCurrentCUDAStream();
        commit_sconv1_kernel<<<(C + 255) / 256, 256, 0, stream>>>(
            sec.data_ptr<float>(), sc.data_ptr<float>(), cols.data_ptr<int64_t>(), S, C
        );
    }

    void commit_attn_visit(
        torch::Tensor ks, torch::Tensor ksc,
        torch::Tensor vs, torch::Tensor vsc,
        torch::Tensor as_, torch::Tensor asc,
        torch::Tensor cols,
        c10::optional<torch::Tensor> k_ring, c10::optional<torch::Tensor> bk,
        c10::optional<torch::Tensor> v_ring, c10::optional<torch::Tensor> bv,
        c10::optional<torch::Tensor> idx, c10::optional<torch::Tensor> dst
    ) {
        int S = ks.size(0), Ck = ks.size(1), H = as_.size(1);
        TORCH_CHECK(S <= 4, "commit_attn_visit supports S <= 4");
        bool has_swa = k_ring.has_value() && k_ring.value().defined();
        int Hk = 0, W = 0, bk_rows = 0, D = 0, n_keep = 0;
        __nv_bfloat16 *kr_p = nullptr, *vr_p = nullptr;
        const __nv_bfloat16 *bk_p = nullptr, *bv_p = nullptr;
        const int64_t *idx_p = nullptr, *dst_p = nullptr;
        int swa_work = 0;
        if (has_swa) {
            auto& kr = k_ring.value();
            auto& bkt = bk.value();
            auto& vr = v_ring.value();
            auto& bvt = bv.value();
            auto& it = idx.value();
            auto& dt = dst.value();
            Hk = kr.size(0); W = kr.size(1); D = kr.size(2);
            bk_rows = bkt.size(1);
            n_keep = it.size(0);
            kr_p = reinterpret_cast<__nv_bfloat16*>(kr.data_ptr());
            bk_p = reinterpret_cast<const __nv_bfloat16*>(bkt.data_ptr());
            vr_p = reinterpret_cast<__nv_bfloat16*>(vr.data_ptr());
            bv_p = reinterpret_cast<const __nv_bfloat16*>(bvt.data_ptr());
            idx_p = it.data_ptr<int64_t>();
            dst_p = dt.data_ptr<int64_t>();
            swa_work = Hk * n_keep * (D >> 3);
        }
        int max_work = std::max(std::max(Ck, H), swa_work);
        dim3 grid((max_work + 255) / 256, has_swa ? 3 : 2);
        auto stream = c10::cuda::getCurrentCUDAStream();
        commit_attn_visit_kernel<<<grid, 256, 0, stream>>>(
            ks.data_ptr<float>(), ksc.data_ptr<float>(),
            vs.data_ptr<float>(), vsc.data_ptr<float>(),
            as_.data_ptr<float>(), asc.data_ptr<float>(),
            cols.data_ptr<int64_t>(),
            kr_p, bk_p, vr_p, bv_p, idx_p, dst_p,
            S, Ck, H, Hk, W, bk_rows, D, n_keep, has_swa
        );
    }

    torch::Tensor bf16_linear_splitk_multi(
        torch::Tensor x0, torch::Tensor w0,
        torch::Tensor x1, torch::Tensor w1,
        c10::optional<torch::Tensor> x2, c10::optional<torch::Tensor> w2,
        torch::Tensor sk_partial
    ) {
        auto x0c = x0.is_contiguous() ? x0 : x0.contiguous();
        auto w0c = w0.is_contiguous() ? w0 : w0.contiguous();
        auto x1c = x1.is_contiguous() ? x1 : x1.contiguous();
        auto w1c = w1.is_contiguous() ? w1 : w1.contiguous();
        bool has2 = x2.has_value() && x2.value().defined();
        torch::Tensor x2c, w2c;
        const __nv_bfloat16 *px2 = nullptr, *pw2 = nullptr;
        if (has2) {
            x2c = x2.value().is_contiguous() ? x2.value() : x2.value().contiguous();
            w2c = w2.value().is_contiguous() ? w2.value() : w2.value().contiguous();
            px2 = reinterpret_cast<const __nv_bfloat16*>(x2c.data_ptr());
            pw2 = reinterpret_cast<const __nv_bfloat16*>(w2c.data_ptr());
        }
        int B = has2 ? 3 : 2;
        int M = x0c.size(0), K = x0c.size(1), N = w0c.size(0);
        auto out = torch::empty({B, M, N}, x0c.options().dtype(torch::kBFloat16));
        if (M == 0 || N == 0) return out;
        int SK = (B == 3) ? 4 : 6;
        auto stream = c10::cuda::getCurrentCUDAStream();
        float* pp = sk_partial.data_ptr<float>();
        dim3 g_sk((N + 15) / 16, SK, B);
        const __nv_bfloat16* px0 = reinterpret_cast<const __nv_bfloat16*>(x0c.data_ptr());
        const __nv_bfloat16* pw0 = reinterpret_cast<const __nv_bfloat16*>(w0c.data_ptr());
        const __nv_bfloat16* px1 = reinterpret_cast<const __nv_bfloat16*>(x1c.data_ptr());
        const __nv_bfloat16* pw1 = reinterpret_cast<const __nv_bfloat16*>(w1c.data_ptr());
        if (M <= 16) bf16_splitk_part_multi_kernel<1><<<g_sk, 64, 0, stream>>>(px0, px1, px2, pw0, pw1, pw2, pp, M, N, K, SK);
        else if (M <= 32) bf16_splitk_part_multi_kernel<2><<<g_sk, 64, 0, stream>>>(px0, px1, px2, pw0, pw1, pw2, pp, M, N, K, SK);
        else if (M <= 48) bf16_splitk_part_multi_kernel<3><<<g_sk, 64, 0, stream>>>(px0, px1, px2, pw0, pw1, pw2, pp, M, N, K, SK);
        else if (M <= 64) bf16_splitk_part_multi_kernel<4><<<g_sk, 64, 0, stream>>>(px0, px1, px2, pw0, pw1, pw2, pp, M, N, K, SK);
        else if (M <= 80) bf16_splitk_part_multi_kernel<5><<<g_sk, 64, 0, stream>>>(px0, px1, px2, pw0, pw1, pw2, pp, M, N, K, SK);
        else bf16_splitk_part_multi_kernel<6><<<g_sk, 64, 0, stream>>>(px0, px1, px2, pw0, pw1, pw2, pp, M, N, K, SK);
        int MN = M * N;
        bf16_splitk_reduce_multi_kernel<<<(B * MN + 255) / 256, 256, 0, stream>>>(
            pp, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), B, MN, SK
        );
        return out;
    }

    std::vector<torch::Tensor> fused_lat_msg_mix_rms_rows(
        torch::Tensor h,
        torch::Tensor m0, c10::optional<torch::Tensor> m1, c10::optional<torch::Tensor> m2,
        torch::Tensor lh, torch::Tensor lm,
        torch::Tensor inv_h,
        torch::Tensor iq, c10::optional<torch::Tensor> ik, c10::optional<torch::Tensor> iv,
        torch::Tensor fg0, c10::optional<torch::Tensor> fg1, c10::optional<torch::Tensor> fg2,
        c10::optional<torch::Tensor> nw0, c10::optional<torch::Tensor> nw1, c10::optional<torch::Tensor> nw2,
        torch::Tensor psq_ws, double eps, bool out_bf16
    ) {
        auto hc = h.is_contiguous() ? h : h.contiguous();
        auto m0c = m0.is_contiguous() ? m0 : m0.contiguous();
        auto lhc = lh.is_contiguous() ? lh : lh.contiguous();
        auto lmc = lm.is_contiguous() ? lm : lm.contiguous();
        auto ihc = inv_h.is_contiguous() ? inv_h : inv_h.contiguous();
        auto iqc = iq.is_contiguous() ? iq : iq.contiguous();
        auto fg0c = fg0.is_contiguous() ? fg0 : fg0.contiguous();
        bool is_qkv = m1.has_value() && m1.value().defined();
        int B_G = is_qkv ? 3 : 1;
        int M = hc.size(0), H = hc.size(1);
        int n_hblk = (H + 63) / 64;
        auto opts = hc.options().dtype(torch::kBFloat16);
        auto o0 = torch::empty({M, H}, opts);
        torch::Tensor o1, o2, m1c, m2c, ikc, ivc, fg1c, fg2c;
        const __nv_bfloat16 *pm1 = nullptr, *pm2 = nullptr, *pik = nullptr, *piv = nullptr, *pfg1 = nullptr, *pfg2 = nullptr;
        __nv_bfloat16 *po1 = nullptr, *po2 = nullptr;
        if (is_qkv) {
            m1c = m1.value().is_contiguous() ? m1.value() : m1.value().contiguous();
            m2c = m2.value().is_contiguous() ? m2.value() : m2.value().contiguous();
            ikc = ik.value().is_contiguous() ? ik.value() : ik.value().contiguous();
            ivc = iv.value().is_contiguous() ? iv.value() : iv.value().contiguous();
            fg1c = fg1.value().is_contiguous() ? fg1.value() : fg1.value().contiguous();
            fg2c = fg2.value().is_contiguous() ? fg2.value() : fg2.value().contiguous();
            o1 = torch::empty({M, H}, opts);
            o2 = torch::empty({M, H}, opts);
            pm1 = reinterpret_cast<const __nv_bfloat16*>(m1c.data_ptr());
            pm2 = reinterpret_cast<const __nv_bfloat16*>(m2c.data_ptr());
            pik = reinterpret_cast<const __nv_bfloat16*>(ikc.data_ptr());
            piv = reinterpret_cast<const __nv_bfloat16*>(ivc.data_ptr());
            pfg1 = reinterpret_cast<const __nv_bfloat16*>(fg1c.data_ptr());
            pfg2 = reinterpret_cast<const __nv_bfloat16*>(fg2c.data_ptr());
            po1 = reinterpret_cast<__nv_bfloat16*>(o1.data_ptr());
            po2 = reinterpret_cast<__nv_bfloat16*>(o2.data_ptr());
        }
        if (M == 0) {
            if (is_qkv) {
                if (out_bf16) return {o0, o1, o2};
                return {o0.to(torch::kFloat32), o1.to(torch::kFloat32), o2.to(torch::kFloat32)};
            }
            if (out_bf16) return {o0};
            return {o0.to(torch::kFloat32)};
        }
        torch::Tensor nw0c, nw1c, nw2c;
        const void *pnw0 = nullptr, *pnw1 = nullptr, *pnw2 = nullptr;
        bool f32_0 = false, f32_1 = false, f32_2 = false;
        if (nw0.has_value() && nw0.value().defined()) {
            nw0c = nw0.value().is_contiguous() ? nw0.value() : nw0.value().contiguous();
            pnw0 = nw0c.data_ptr(); f32_0 = (nw0c.dtype() == torch::kFloat32);
        }
        if (is_qkv && nw1.has_value() && nw1.value().defined()) {
            nw1c = nw1.value().is_contiguous() ? nw1.value() : nw1.value().contiguous();
            pnw1 = nw1c.data_ptr(); f32_1 = (nw1c.dtype() == torch::kFloat32);
        }
        if (is_qkv && nw2.has_value() && nw2.value().defined()) {
            nw2c = nw2.value().is_contiguous() ? nw2.value() : nw2.value().contiguous();
            pnw2 = nw2c.data_ptr(); f32_2 = (nw2c.dtype() == torch::kFloat32);
        }
        bool any_nw = (pnw0 != nullptr) || (pnw1 != nullptr) || (pnw2 != nullptr);
        float* psq = any_nw ? psq_ws.data_ptr<float>() : nullptr;
        int lh_stride_m = (int)lhc.stride(0);
        dim3 g1(n_hblk, B_G);
        auto stream = c10::cuda::getCurrentCUDAStream();
        const __nv_bfloat16* ph = reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr());
        const __nv_bfloat16* pm0 = reinterpret_cast<const __nv_bfloat16*>(m0c.data_ptr());
        const __nv_bfloat16* plh = reinterpret_cast<const __nv_bfloat16*>(lhc.data_ptr());
        const __nv_bfloat16* plm = reinterpret_cast<const __nv_bfloat16*>(lmc.data_ptr());
        const __nv_bfloat16* pih = reinterpret_cast<const __nv_bfloat16*>(ihc.data_ptr());
        const __nv_bfloat16* piq = reinterpret_cast<const __nv_bfloat16*>(iqc.data_ptr());
        const __nv_bfloat16* pfg0 = reinterpret_cast<const __nv_bfloat16*>(fg0c.data_ptr());
        __nv_bfloat16* po0 = reinterpret_cast<__nv_bfloat16*>(o0.data_ptr());
        if (M <= 16) fused_lat_msg_mix_sq_rows_kernel<1><<<g1, 128, 0, stream>>>(ph, pm0, pm1, pm2, plh, lh_stride_m, plm, pih, piq, pik, piv, pfg0, pfg1, pfg2, po0, po1, po2, psq, any_nw, M, H, n_hblk);
        else if (M <= 32) fused_lat_msg_mix_sq_rows_kernel<2><<<g1, 128, 0, stream>>>(ph, pm0, pm1, pm2, plh, lh_stride_m, plm, pih, piq, pik, piv, pfg0, pfg1, pfg2, po0, po1, po2, psq, any_nw, M, H, n_hblk);
        else if (M <= 48) fused_lat_msg_mix_sq_rows_kernel<3><<<g1, 128, 0, stream>>>(ph, pm0, pm1, pm2, plh, lh_stride_m, plm, pih, piq, pik, piv, pfg0, pfg1, pfg2, po0, po1, po2, psq, any_nw, M, H, n_hblk);
        else if (M <= 64) fused_lat_msg_mix_sq_rows_kernel<4><<<g1, 128, 0, stream>>>(ph, pm0, pm1, pm2, plh, lh_stride_m, plm, pih, piq, pik, piv, pfg0, pfg1, pfg2, po0, po1, po2, psq, any_nw, M, H, n_hblk);
        else if (M <= 80) fused_lat_msg_mix_sq_rows_kernel<5><<<g1, 128, 0, stream>>>(ph, pm0, pm1, pm2, plh, lh_stride_m, plm, pih, piq, pik, piv, pfg0, pfg1, pfg2, po0, po1, po2, psq, any_nw, M, H, n_hblk);
        else fused_lat_msg_mix_sq_rows_kernel<6><<<g1, 128, 0, stream>>>(ph, pm0, pm1, pm2, plh, lh_stride_m, plm, pih, piq, pik, piv, pfg0, pfg1, pfg2, po0, po1, po2, psq, any_nw, M, H, n_hblk);
        if (any_nw) {
            dim3 g2((M + 3) / 4, B_G);
            rms_scale_from_partial_bf16_kernel<<<g2, 128, 0, stream>>>(
                po0, po1, po2, psq, pnw0, f32_0, pnw1, f32_1, pnw2, f32_2, M, H, n_hblk, (float)eps
            );
        }
        if (is_qkv) {
            if (out_bf16) return {o0, o1, o2};
            return {o0.to(torch::kFloat32), o1.to(torch::kFloat32), o2.to(torch::kFloat32)};
        }
        if (out_bf16) return {o0};
        return {o0.to(torch::kFloat32)};
    }

    std::tuple<torch::Tensor, torch::Tensor> qk_clip_log_pair(
        torch::Tensor q_in, torch::Tensor q_scale,
        torch::Tensor r_in, torch::Tensor r_scale,
        c10::optional<torch::Tensor> pos,
        double q_thr, double r_thr, double log_alpha, int64_t log_n_floor
    ) {
        int M = q_in.size(0), Hq = q_in.size(1);
        auto qc = (q_in.stride(2) == 1 && q_in.dtype() == torch::kBFloat16) ? q_in : q_in.to(torch::kBFloat16).contiguous();
        auto rc = (r_in.stride(2) == 1 && r_in.dtype() == torch::kBFloat16) ? r_in : r_in.to(torch::kBFloat16).contiguous();
        auto qsc = q_scale.is_contiguous() ? q_scale : q_scale.contiguous();
        auto rsc = r_scale.is_contiguous() ? r_scale : r_scale.contiguous();
        auto q_out = torch::empty({M, Hq, 128}, qc.options());
        auto r_out = torch::empty({M, Hq, 16}, rc.options());
        if (M == 0) return {q_out, r_out};
        bool has_pos = pos.has_value() && pos.value().defined();
        torch::Tensor posc;
        const void* posp = nullptr;
        bool pos_i64 = false;
        if (has_pos) {
            posc = pos.value().is_contiguous() ? pos.value() : pos.value().contiguous();
            posp = posc.data_ptr();
            pos_i64 = (posc.dtype() == torch::kInt64);
        }
        dim3 grid(M, Hq);
        auto stream = c10::cuda::getCurrentCUDAStream();
        qk_clip_log_pair_kernel<<<grid, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr()), qc.stride(0), qc.stride(1),
            qsc.data_ptr(), qsc.dtype() == torch::kFloat32,
            reinterpret_cast<const __nv_bfloat16*>(rc.data_ptr()), rc.stride(0), rc.stride(1),
            rsc.data_ptr(), rsc.dtype() == torch::kFloat32,
            posp, has_pos, pos_i64,
            reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(r_out.data_ptr()),
            Hq, (float)q_thr, (float)r_thr, (float)log_alpha, 1.0f / (float)log_n_floor
        );
        return {q_out, r_out};
    }

    PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
        m.def("quant_nvfp4_rows", &quant_nvfp4_rows);
        m.def("quant_mxfp8_rows", &quant_mxfp8_rows);
        m.def("quant_fp8_rows", &quant_fp8_rows);
        m.def("fi_nvfp4_prep", &fi_nvfp4_prep);
        m.def("fi_swiglu_quant_nvfp4", &fi_swiglu_quant_nvfp4);
        m.def("fi_gather_reduce_bf16", &fi_gather_reduce_bf16);
        m.def("mx_prefill_prep", &mx_prefill_prep);
        m.def("nvfp4_moe_decode_body", &nvfp4_moe_decode_body);
        m.def("mxfp8_moe_decode_body", &mxfp8_moe_decode_body);
        m.def("mxfp8_moe_prefill_body", &mxfp8_moe_prefill_body);
        m.def("bf16_linear_mma_rows", &bf16_linear_mma_rows);
        m.def("fp8_linear_mma_rows", &fp8_linear_mma_rows);
        m.def("fp8_mma_linear_rows", &fp8_mma_linear_rows);
        m.def("nvfp4_linear_mma_rows", &nvfp4_linear_mma_rows);
        m.def("inkling2_route_post_topk8", &inkling2_route_post_topk8);
        m.def("bf16_linear_splitk_multi", &bf16_linear_splitk_multi);
        m.def("bf16_linear_reg_v3_test", &bf16_linear_reg_v3_test);
        m.def("dflash2_walk_sampled", &dflash2_walk_sampled);
        m.def("dflash2_tree_walk", &dflash2_tree_walk);
        m.def("rel_logits_rows_tc", &rel_logits_rows_tc);
        m.def("sconv_static_multi", &sconv_static_multi);
        m.def("sconv_static_multi_kv_norm", &sconv_static_multi_kv_norm);
        m.def("sconv_dynamic_multi_kv_norm", &sconv_dynamic_multi_kv_norm);
        m.def("rel_sink_attn_rows_multi_sm121", &rel_sink_attn_rows_multi_sm121);
        m.def("commit_inkling2_all", &commit_inkling2_all);
        m.def("inv_rms_rows", &inv_rms_rows);
        m.def("inv_rms_pair", &inv_rms_pair);
        m.def("inv_rms_quad", &inv_rms_quad);
        m.def("fused_lat_msg_mix_rms_mma", &fused_lat_msg_mix_rms_mma);
        m.def("fused_lat_msg_mix_rms_rows", &fused_lat_msg_mix_rms_rows);
        m.def("qk_clip_log_pair", &qk_clip_log_pair);
        m.def("rel_sink_attn_chunk_sm121", &rel_sink_attn_chunk_sm121);
        m.def("sconv_static_kv_norm_chunk", &sconv_static_kv_norm_chunk);
        m.def("sconv_dynamic_kv_norm_chunk", &sconv_dynamic_kv_norm_chunk);
        m.def("sconv_static_chunk_vec8", &sconv_static_chunk_vec8);
        m.def("sconv_static_chunk_vec8_add", &sconv_static_chunk_vec8_add);
        m.def("pass_reset_messages_chunk", &pass_reset_messages_chunk);
        m.def("nvfp4_scales_from_amax_buf", &nvfp4_scales_from_amax_buf);
        m.def("nvfp4_scales_from_bf16", &nvfp4_scales_from_bf16);
        m.def("msg_mix_rms_vec8", &msg_mix_rms_vec8);
        m.def("commit_sconv1", &commit_sconv1);
        m.def("commit_attn_visit", &commit_attn_visit);
    }
    