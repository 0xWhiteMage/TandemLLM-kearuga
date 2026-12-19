// ---------------------------------------------------------------------------------------------
// Muse Glimmer 1.5 SM121a direct mul1 -> FP8 E4M3 prefill kernels.
//
// Key algebraic property of EXL3 mul1 codebook: across all 65,536 16-bit trellis windows,
// Wi in [-3.453125, +3.34765625] -> Wi * 128.0 in [-442.0, +428.5] <= 448.0 (exact E4M3 range,
// exact power-of-two inverse scale 1/128 = 0.0078125, ZERO weight-side amax reduction!).
//
// Bit-window extraction & mul1 decode follow exllamav3 (MIT License -- Copyright (c) 2025 Turboderp).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace {

struct FragB { uint32_t r[2]; };

__device__ __forceinline__ uint32_t fshift(const uint32_t b, const uint32_t a, int shift) {
    uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
    return (uint32_t)(merged >> shift);
}
#define FSHF_IMM(dst, lo, hi, imm) asm("shf.r.wrap.b32 %0, %1, %2, " #imm ";" : "=r"(dst) : "r"(lo), "r"(hi))
#define BFE16_IMM(dst, src, imm) asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))

__device__ __forceinline__ uint32_t dec2(uint32_t w0, uint32_t w1) {
    uint32_t x0 = (w0 & 0xffffu) * 0x83DCD12Du;
    uint32_t x1 = (w1 & 0xffffu) * 0x83DCD12Du;
    uint32_t s0 = __dp4a(x0, 0x01010101u, 0x6400u);
    uint32_t s1 = __dp4a(x1, 0x01010101u, 0x6400u);
    __half2 h = __halves2half2(__ushort_as_half((unsigned short)s0), __ushort_as_half((unsigned short)s1));
    __half2 r = __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
    return *reinterpret_cast<uint32_t*>(&r);
}

template <int bits>
__device__ __forceinline__ void dq4(const uint32_t* ptr, int t_offset, FragB& frag) {
    int b0 = (t_offset + 257) * bits - 16;
    int b1 = b0 + 3 * bits;
    int b2 = b1 + 16;
    int i0 = b0 / 32;
    int i2 = (b2 - 1) / 32;
    int s2 = (i2 + 1) * 32 - b2;
    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i2 % (bits * 256 / 32)];
    uint32_t w3 = fshift(b, a, s2);
    uint32_t w2 = fshift(b, a, s2 + bits);
    uint32_t w1 = fshift(b, a, s2 + bits * 2);
    uint32_t w0 = fshift(b, a, s2 + bits * 3);
    frag.r[0] = dec2(w0, w1);
    frag.r[1] = dec2(w2, w3);
}

template <int bits>
__device__ __forceinline__ void dq2x2(const uint32_t* ptr, int t_offset, FragB& frag) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int b0 = (t_offset + 2 * i + 257) * bits - 16;
        int b1 = b0 + 1 * bits;
        int b2 = b1 + 16;
        int i0 = b0 / 32;
        int i2 = (b2 - 1) / 32;
        int s2 = (i2 + 1) * 32 - b2;
        uint32_t a = ptr[i0 % (bits * 256 / 32)];
        uint32_t b = ptr[i2 % (bits * 256 / 32)];
        uint32_t w1 = fshift(b, a, s2);
        uint32_t w0 = fshift(b, a, s2 + bits);
        frag.r[i] = dec2(w0, w1);
    }
}

template <int bits, int align>
__device__ __forceinline__ void dq8(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1) {
    int b1 = (t_offset + 257) * bits;
    int b0 = b1 - 16;
    int b2 = b1 + bits * 7;
    int i0 = b0 / 32;
    int i2 = (b2 - 1) / 32;
    int s2 = (i2 + 1) * 32 - b2;
    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i2 % (bits * 256 / 32)];
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (align == 1) {
        w7 = fshift(b, a, s2);            w6 = fshift(b, a, s2 + bits);
        w5 = fshift(b, a, s2 + bits * 2); w4 = fshift(b, a, s2 + bits * 3);
        w3 = fshift(b, a, s2 + bits * 4); w2 = fshift(b, a, s2 + bits * 5);
        w1 = fshift(b, a, s2 + bits * 6); w0 = fshift(b, a, s2 + bits * 7);
    }
    if constexpr (align == 4) {
        w7 = fshift(b, a, s2); w6 = w7 >> bits; w5 = w6 >> bits; w4 = w5 >> bits;
        w3 = fshift(b, a, s2 + bits * 4); w2 = w3 >> bits; w1 = w2 >> bits; w0 = w1 >> bits;
    }
    frag0.r[0] = dec2(w0, w1); frag0.r[1] = dec2(w2, w3);
    frag1.r[0] = dec2(w4, w5); frag1.r[1] = dec2(w6, w7);
}

__device__ __forceinline__ void dq8_aligned_4bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1) {
    uint32_t i0, i1, a, b, s, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 3;
    i0 = (i1 + 31) & 31;
    a = ptr[i0];
    b = ptr[i1];
    FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 4);
    BFE16_IMM(w5, b, 8);
    BFE16_IMM(w4, b, 12);
    BFE16_IMM(w3, b, 16);
    w2 = s & 0xffff;
    BFE16_IMM(w1, s, 4);
    BFE16_IMM(w0, s, 8);
    frag0.r[0] = dec2(w0, w1); frag0.r[1] = dec2(w2, w3);
    frag1.r[0] = dec2(w4, w5); frag1.r[1] = dec2(w6, w7);
}

__device__ __forceinline__ void dq8_aligned_2bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1) {
    uint32_t i0, i1, a, b, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 4;
    i0 = (i1 + 15) & 15;
    a = ptr[i0];
    b = ptr[i1];
    b = fshift(b, a, ((~t_offset) & 8) << 1);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 2);
    BFE16_IMM(w5, b, 4);
    BFE16_IMM(w4, b, 6);
    BFE16_IMM(w3, b, 8);
    BFE16_IMM(w2, b, 10);
    BFE16_IMM(w1, b, 12);
    BFE16_IMM(w0, b, 14);
    frag0.r[0] = dec2(w0, w1); frag0.r[1] = dec2(w2, w3);
    frag1.r[0] = dec2(w4, w5); frag1.r[1] = dec2(w6, w7);
}

__host__ __device__ constexpr int tile_u32(int bits) {
    return bits >= 10 ? 8 * (bits / 10) + 4 : 8 * bits;
}

template <int KA>
__device__ __forceinline__ void dq8_frac(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1) {
    constexpr int NW = 8 * KA + 4, R = 32 * NW;
    const int s0 = ((t_offset + 1) * KA + (t_offset >> 1) - 16 + R) % R;
    const int i0 = s0 >> 5, o0 = s0 & 31;
    const uint32_t a = ptr[i0], b = ptr[(i0 + 1) % NW], c = ptr[(i0 + 2) % NW];
    uint32_t w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = o0 + j * KA + ((j + 1) >> 1);
        w[j] = r < 32 ? fshift(b, a, 48 - r) : fshift(c, b, 80 - r);
    }
    frag0.r[0] = dec2(w[0], w[1]); frag0.r[1] = dec2(w[2], w[3]);
    frag1.r[0] = dec2(w[4], w[5]); frag1.r[1] = dec2(w[6], w[7]);
}

template <int bits>
__device__ __forceinline__ void dq_tile(const uint32_t* ptr, int idx, FragB& f0, FragB& f1) {
    if constexpr (bits >= 10) dq8_frac<bits / 10>(ptr, idx, f0, f1);
    else if constexpr (bits == 2) dq8_aligned_2bits(ptr, idx, f0, f1);
    else if constexpr (bits == 3) dq8<3, 4>(ptr, idx, f0, f1);
    else if constexpr (bits == 4) dq8_aligned_4bits(ptr, idx, f0, f1);
    else if constexpr (bits == 7) { dq2x2<7>(ptr, idx, f0); dq2x2<7>(ptr, idx + 4, f1); }
    else { dq4<bits>(ptr, idx, f0); dq4<bits>(ptr, idx + 4, f1); }
}

__device__ __forceinline__ uint16_t h2_to_e4m3x2(uint32_t h2_bits, __half2 scale) {
    __half2 h = *reinterpret_cast<const __half2*>(&h2_bits);
    __half2 s = __hmul2(h, scale);
    __half2_raw raw = static_cast<__half2_raw>(s);
    return static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(raw, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ void wht128(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        float p0 = __shfl_xor_sync(0xffffffffu, v0, i);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, i);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, i);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, i);
        if (lane & i) { v0 = p0 - v0; v1 = p1 - v1; v2 = p2 - v2; v3 = p3 - v3; }
        else          { v0 = v0 + p0; v1 = v1 + p1; v2 = v2 + p2; v3 = v3 + p3; }
    }
}

constexpr float RSQRT128 = 0.08838834764831845f;

// ------------------------------------------------------------------------------- Direct mul1 -> FP8 E4M3
// Writes WI8_COL [N_seg, Kin] (row-major along K, so WI8_COL.T is column-major [Kin, N_seg] for scaled_mm).
// Scale factor is fixed 128.0 (exact inverse 1/128 = 0.0078125f, zero amax reduction).
// Grid: (N_seg / 128, Kin / 16), 8 warps (256 threads): warp w decodes 16x16 tile (kt, n_blk*8 + w).
template <int KB>
__global__ void __launch_bounds__(256) recon_fp8_col_kernel(
        const uint32_t* __restrict__ T, int ldt,
        uint8_t* __restrict__ WI8, int Kin, int nt_off) {
    constexpr int TW = tile_u32(KB);
    __shared__ uint32_t s_trellis[8][TW];
    __shared__ uint8_t s_tile[8][16][16];  // [warp][col_n][row_k]

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int kt = blockIdx.y;
    const int nt_local = blockIdx.x * 8 + warp;
    const int nt_global = nt_off + nt_local;
    const uint32_t* src = T + ((size_t)kt * ldt + nt_global) * TW;
    for (int i = lane; i < TW; i += 32) s_trellis[warp][i] = src[i];
    __syncwarp();

    FragB f0, f1;
    dq_tile<KB>(s_trellis[warp], lane * 8, f0, f1);
    const __half2 sc128 = __half2half2(__ushort_as_half(0x5800));  // exact 128.0 in fp16
    const uint16_t p00 = h2_to_e4m3x2(f0.r[0], sc128);
    const uint16_t p01 = h2_to_e4m3x2(f0.r[1], sc128);
    const uint16_t p10 = h2_to_e4m3x2(f1.r[0], sc128);
    const uint16_t p11 = h2_to_e4m3x2(f1.r[1], sc128);

    const int a = lane & 3, col = lane >> 2;
    *reinterpret_cast<uint16_t*>(&s_tile[warp][col][2 * a])         = p00;
    *reinterpret_cast<uint16_t*>(&s_tile[warp][col][2 * a + 8])     = p01;
    *reinterpret_cast<uint16_t*>(&s_tile[warp][col + 8][2 * a])     = p10;
    *reinterpret_cast<uint16_t*>(&s_tile[warp][col + 8][2 * a + 8]) = p11;
    __syncwarp();

    // Lanes 0..15 write 16 coalesced 16-byte rows (one uint4 per column n in 0..15).
    if (lane < 16) {
        const size_t n_row = (size_t)nt_local * 16 + lane;
        const uint4 v = *reinterpret_cast<const uint4*>(&s_tile[warp][lane][0]);
        *reinterpret_cast<uint4*>(WI8 + n_row * Kin + kt * 16) = v;
    }
}

// ------------------------------------------------------------------------------- Fused rot_in -> FP8 E4M3
// Grid (M, G), block 256 (8 warps), dynamic smem = Kin * sizeof(__half).
template <bool SWIGLU>
__global__ void __launch_bounds__(256) rot_in_fp8_kernel(
        const __nv_bfloat16* __restrict__ X, int ldx,
        const __half* __restrict__ SUH,
        uint8_t* __restrict__ XH8, float* __restrict__ ROW_SCALE,
        int M, int Kin) {
    extern __shared__ __half sh_xh[];
    __shared__ float sh_wmax[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m = blockIdx.x, g = blockIdx.y;
    const int nblks = Kin >> 7;
    const __half* suh = SUH + (size_t)g * Kin;

    float tmax = 0.0f;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 sr = *reinterpret_cast<const uint2*>(suh + k);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sr.y);
        float v0, v1, v2, v3;
        if constexpr (SWIGLU) {
            const uint2 gr = *reinterpret_cast<const uint2*>(X + (size_t)m * ldx + k);
            const uint2 ur = *reinterpret_cast<const uint2*>(X + (size_t)m * ldx + Kin + k);
            float gv[4] = {__uint_as_float(gr.x << 16), __uint_as_float(gr.x & 0xffff0000u),
                           __uint_as_float(gr.y << 16), __uint_as_float(gr.y & 0xffff0000u)};
            float uv[4] = {__uint_as_float(ur.x << 16), __uint_as_float(ur.x & 0xffff0000u),
                           __uint_as_float(ur.y << 16), __uint_as_float(ur.y & 0xffff0000u)};
            float av[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float sg = gv[e] * (1.0f / (1.0f + ::expf(-gv[e])));
                av[e] = __bfloat162float(__float2bfloat16_rn(sg * uv[e]));
            }
            v0 = av[0] * __low2float(s01); v1 = av[1] * __high2float(s01);
            v2 = av[2] * __low2float(s23); v3 = av[3] * __high2float(s23);
        } else {
            const uint2 xr = *reinterpret_cast<const uint2*>(X + (size_t)m * ldx + k);
            v0 = __uint_as_float(xr.x << 16) * __low2float(s01);
            v1 = __uint_as_float(xr.x & 0xffff0000u) * __high2float(s01);
            v2 = __uint_as_float(xr.y << 16) * __low2float(s23);
            v3 = __uint_as_float(xr.y & 0xffff0000u) * __high2float(s23);
        }
        wht128(v0, v1, v2, v3, lane);
        v0 *= RSQRT128; v1 *= RSQRT128; v2 *= RSQRT128; v3 *= RSQRT128;
        tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        __half2 o01 = __floats2half2_rn(v0, v1), o23 = __floats2half2_rn(v2, v3);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(sh_xh + k) = o;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
    }
    if (lane == 0) sh_wmax[warp] = tmax;
    __syncthreads();
    if (warp == 0) {
        float bmax = lane < 8 ? sh_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, off));
        }
        if (lane == 0) {
            const float sc = fmaxf(bmax, 1e-6f) / 448.0f;
            sh_wmax[0] = 1.0f / sc;
            ROW_SCALE[(size_t)g * M + m] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = sh_wmax[0];
    uint8_t* dst = XH8 + ((size_t)g * M + m) * Kin;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 hr = *reinterpret_cast<const uint2*>(sh_xh + k);
        const __half2 h01 = *reinterpret_cast<const __half2*>(&hr.x);
        const __half2 h23 = *reinterpret_cast<const __half2*>(&hr.y);
        float2 f01 = make_float2(__low2float(h01) * inv_sc, __high2float(h01) * inv_sc);
        float2 f23 = make_float2(__low2float(h23) * inv_sc, __high2float(h23) * inv_sc);
        uint16_t p01 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f01, __NV_SATFINITE, __NV_E4M3));
        uint16_t p23 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f23, __NV_SATFINITE, __NV_E4M3));
        uint32_t packed = (uint32_t)p01 | ((uint32_t)p23 << 16);
        *reinterpret_cast<uint32_t*>(dst + k) = packed;
    }
}

// ------------------------------------------------------------------------------- BF16 rot_out
// Y[m, n] = bf16( WHT128(YP[m, :]) * (ROW_SCALE[m] * RSQRT128) * SVH[n] ), grid (N/128/4, M), 4 warps.
__global__ void __launch_bounds__(128) rot_out_bf16_kernel(
        const __nv_bfloat16* __restrict__ YP, int ldp,
        const float* __restrict__ ROW_SCALE,
        const __half* __restrict__ SVH,
        __nv_bfloat16* __restrict__ Y, int ldy, int M, int N) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blk = blockIdx.x * 4 + warp;
    if (blk * 128 >= N) return;
    const int m = blockIdx.y;
    const int n = blk * 128 + 4 * lane;
    const float sc = ROW_SCALE[m] * RSQRT128;
    const uint2 yr = *reinterpret_cast<const uint2*>(YP + (size_t)m * ldp + n);
    float v0 = __uint_as_float(yr.x << 16), v1 = __uint_as_float(yr.x & 0xffff0000u);
    float v2 = __uint_as_float(yr.y << 16), v3 = __uint_as_float(yr.y & 0xffff0000u);
    wht128(v0, v1, v2, v3, lane);
    const uint2 sv = *reinterpret_cast<const uint2*>(SVH + n);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
    v0 = v0 * sc * __low2float(s01);  v1 = v1 * sc * __high2float(s01);
    v2 = v2 * sc * __low2float(s23);  v3 = v3 * sc * __high2float(s23);
    __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1), o23 = __floats2bfloat162_rn(v2, v3);
    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(Y + (size_t)m * ldy + n) = o;
}

// ------------------------------------------------------------------------------- Fused MLP Bridge -> FP8
// Eliminates [M, 2*I] BF16 `gu` write+read (34 GB/4k chunk across 52 layers):
//   g = bf16(WHT128(YP_G) * RSC_G * RSQRT128 * SVG)
//   u = bf16(WHT128(YP_U) * RSC_U * RSQRT128 * SVU)
//   a = bf16(fp32(g * sigmoid(g)) * u)
//   xh = WHT128(a * SUH_D) * RSQRT128 -> per-row amax -> FP8 E4M3 XH8_D + RSC_D
// Grid (M,), block 256 (8 warps), dynamic smem = I * sizeof(__half).
__global__ void __launch_bounds__(256) mlp_bridge_fp8_kernel(
        const __nv_bfloat16* __restrict__ YP_G, int ldg,
        const __nv_bfloat16* __restrict__ YP_U, int ldu,
        const float* __restrict__ RSC_G, const float* __restrict__ RSC_U,
        const __half* __restrict__ SVG, const __half* __restrict__ SVU,
        const __half* __restrict__ SUH_D,
        uint8_t* __restrict__ XH8_D, float* __restrict__ RSC_D,
        int M, int I) {
    extern __shared__ __half sh_xh[];
    __shared__ float sh_wmax[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m = blockIdx.x;
    const int nblks = I >> 7;
    const float sc_g = RSC_G[m] * RSQRT128;
    const float sc_u = RSC_U[m] * RSQRT128;

    float tmax = 0.0f;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 gr = *reinterpret_cast<const uint2*>(YP_G + (size_t)m * ldg + k);
        const uint2 ur = *reinterpret_cast<const uint2*>(YP_U + (size_t)m * ldu + k);
        float g[4] = {__uint_as_float(gr.x << 16), __uint_as_float(gr.x & 0xffff0000u),
                      __uint_as_float(gr.y << 16), __uint_as_float(gr.y & 0xffff0000u)};
        float u[4] = {__uint_as_float(ur.x << 16), __uint_as_float(ur.x & 0xffff0000u),
                      __uint_as_float(ur.y << 16), __uint_as_float(ur.y & 0xffff0000u)};
        wht128(g[0], g[1], g[2], g[3], lane);
        wht128(u[0], u[1], u[2], u[3], lane);

        const uint2 sg_r = *reinterpret_cast<const uint2*>(SVG + k);
        const uint2 su_r = *reinterpret_cast<const uint2*>(SVU + k);
        const uint2 sd_r = *reinterpret_cast<const uint2*>(SUH_D + k);
        const __half2 sg01 = *reinterpret_cast<const __half2*>(&sg_r.x), sg23 = *reinterpret_cast<const __half2*>(&sg_r.y);
        const __half2 su01 = *reinterpret_cast<const __half2*>(&su_r.x), su23 = *reinterpret_cast<const __half2*>(&su_r.y);
        const __half2 sd01 = *reinterpret_cast<const __half2*>(&sd_r.x), sd23 = *reinterpret_cast<const __half2*>(&sd_r.y);
        const float sv_g[4] = {__low2float(sg01), __high2float(sg01), __low2float(sg23), __high2float(sg23)};
        const float sv_u[4] = {__low2float(su01), __high2float(su01), __low2float(su23), __high2float(su23)};
        const float su_d[4] = {__low2float(sd01), __high2float(sd01), __low2float(sd23), __high2float(sd23)};

        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float gb = __bfloat162float(__float2bfloat16_rn(g[e] * sc_g * sv_g[e]));
            const float ub = __bfloat162float(__float2bfloat16_rn(u[e] * sc_u * sv_u[e]));
            const float silu = gb * (1.0f / (1.0f + ::expf(-gb)));
            const float ab = __bfloat162float(__float2bfloat16_rn(silu * ub));
            v[e] = ab * su_d[e];
        }
        wht128(v[0], v[1], v[2], v[3], lane);
        v[0] *= RSQRT128; v[1] *= RSQRT128; v[2] *= RSQRT128; v[3] *= RSQRT128;
        tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        __half2 o01 = __floats2half2_rn(v[0], v[1]), o23 = __floats2half2_rn(v[2], v[3]);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(sh_xh + k) = o;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
    }
    if (lane == 0) sh_wmax[warp] = tmax;
    __syncthreads();
    if (warp == 0) {
        float bmax = lane < 8 ? sh_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, off));
        }
        if (lane == 0) {
            const float sc = fmaxf(bmax, 1e-6f) / 448.0f;
            sh_wmax[0] = 1.0f / sc;
            RSC_D[m] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = sh_wmax[0];
    uint8_t* dst = XH8_D + (size_t)m * I;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 hr = *reinterpret_cast<const uint2*>(sh_xh + k);
        const __half2 h01 = *reinterpret_cast<const __half2*>(&hr.x);
        const __half2 h23 = *reinterpret_cast<const __half2*>(&hr.y);
        float2 f01 = make_float2(__low2float(h01) * inv_sc, __high2float(h01) * inv_sc);
        float2 f23 = make_float2(__low2float(h23) * inv_sc, __high2float(h23) * inv_sc);
        uint16_t p01 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f01, __NV_SATFINITE, __NV_E4M3));
        uint16_t p23 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f23, __NV_SATFINITE, __NV_E4M3));
        uint32_t packed = (uint32_t)p01 | ((uint32_t)p23 << 16);
        *reinterpret_cast<uint32_t*>(dst + k) = packed;
    }
}

}  // namespace

void muse_exl3_recon_fp8(torch::Tensor t, torch::Tensor wi8, int64_t kb, int64_t n0) {
    const at::cuda::OptionalCUDAGuard guard(t.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(t.dtype() == torch::kInt16 && t.dim() == 3 && t.stride(2) == 1 && t.stride(1) == t.size(2), "trellis");
    TORCH_CHECK(wi8.is_contiguous() && wi8.dim() == 2 && wi8.element_size() == 1, "wi8 [N_seg, Kin] fp8/u8");
    const int Kin = (int)t.size(0) * 16;
    const int n_seg = (int)wi8.size(0);
    const int ldt = (int)(t.stride(0) / t.stride(1));
    TORCH_CHECK(wi8.size(1) == Kin && n_seg % 128 == 0 && n0 % 128 == 0, "recon_fp8 shapes");
    dim3 grid(n_seg / 128, Kin / 16);
    uint8_t* out = reinterpret_cast<uint8_t*>(wi8.data_ptr());
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(t.data_ptr());
    const int nt_off = (int)(n0 / 16);
    switch (kb) {
        case 2: recon_fp8_col_kernel<2><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 3: recon_fp8_col_kernel<3><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 4: recon_fp8_col_kernel<4><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 5: recon_fp8_col_kernel<5><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 6: recon_fp8_col_kernel<6><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 7: recon_fp8_col_kernel<7><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 8: recon_fp8_col_kernel<8><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 15: recon_fp8_col_kernel<15><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 25: recon_fp8_col_kernel<25><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 35: recon_fp8_col_kernel<35><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        default: TORCH_CHECK(false, "muse_exl3_recon_fp8: bad kb ", kb);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "muse_exl3_recon_fp8 launch failed");
}

void muse_exl3_rot_in_fp8(torch::Tensor x, torch::Tensor suh, torch::Tensor xh8, torch::Tensor row_scale) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0, "x bf16");
    const int M = (int)x.size(0), Kin = (int)x.size(1), G = (int)suh.size(0);
    TORCH_CHECK(Kin % 128 == 0 && suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.size(1) == Kin, "suh");
    TORCH_CHECK(xh8.is_contiguous() && xh8.element_size() == 1 && xh8.numel() == (int64_t)G * M * Kin, "xh8");
    TORCH_CHECK(row_scale.dtype() == torch::kFloat && row_scale.is_contiguous() && row_scale.numel() == (int64_t)G * M, "row_scale");
    if (M == 0) return;
    const size_t smem = (size_t)Kin * sizeof(__half);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(rot_in_fp8_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    rot_in_fp8_kernel<false><<<dim3(M, G), 256, smem, st>>>(
        (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0),
        (const __half*)suh.data_ptr(),
        reinterpret_cast<uint8_t*>(xh8.data_ptr()),
        (float*)row_scale.data_ptr(), M, Kin);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "muse_exl3_rot_in_fp8 launch failed");
}

void muse_exl3_swiglu_rot_in_fp8(torch::Tensor gu, torch::Tensor suh, torch::Tensor xh8, torch::Tensor row_scale) {
    const at::cuda::OptionalCUDAGuard guard(gu.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(gu.dtype() == torch::kBFloat16 && gu.dim() == 2 && gu.stride(1) == 1 && gu.stride(0) % 4 == 0, "gu bf16");
    const int M = (int)gu.size(0), Kin = (int)(gu.size(1) / 2);
    TORCH_CHECK(gu.size(1) == 2 * Kin && Kin % 128 == 0, "gu shape");
    TORCH_CHECK(suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.numel() == Kin, "suh");
    TORCH_CHECK(xh8.is_contiguous() && xh8.element_size() == 1 && xh8.numel() == (int64_t)M * Kin, "xh8");
    TORCH_CHECK(row_scale.dtype() == torch::kFloat && row_scale.is_contiguous() && row_scale.numel() == (int64_t)M, "row_scale");
    if (M == 0) return;
    const size_t smem = (size_t)Kin * sizeof(__half);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(rot_in_fp8_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    rot_in_fp8_kernel<true><<<dim3(M, 1), 256, smem, st>>>(
        (const __nv_bfloat16*)gu.data_ptr(), (int)gu.stride(0),
        (const __half*)suh.data_ptr(),
        reinterpret_cast<uint8_t*>(xh8.data_ptr()),
        (float*)row_scale.data_ptr(), M, Kin);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "muse_exl3_swiglu_rot_in_fp8 launch failed");
}

void muse_exl3_rot_out_bf16(torch::Tensor yp, torch::Tensor row_scale, torch::Tensor svh, torch::Tensor y) {
    const at::cuda::OptionalCUDAGuard guard(yp.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(yp.dtype() == torch::kBFloat16 && yp.dim() == 2 && yp.stride(1) == 1 && yp.stride(0) % 4 == 0, "yp bf16");
    TORCH_CHECK(y.dtype() == torch::kBFloat16 && y.dim() == 2 && y.stride(1) == 1 && y.stride(0) % 4 == 0, "y bf16");
    const int M = (int)yp.size(0), N = (int)yp.size(1);
    TORCH_CHECK(row_scale.dtype() == torch::kFloat && row_scale.is_contiguous() && row_scale.numel() == M, "row_scale");
    TORCH_CHECK(N % 128 == 0 && y.size(0) == M && y.size(1) == N && svh.dtype() == torch::kHalf && svh.numel() == N, "rot_out shapes");
    if (M == 0) return;
    rot_out_bf16_kernel<<<dim3((N / 128 + 3) / 4, M), 128, 0, st>>>(
        (const __nv_bfloat16*)yp.data_ptr(), (int)yp.stride(0),
        (const float*)row_scale.data_ptr(),
        (const __half*)svh.data_ptr(),
        (__nv_bfloat16*)y.data_ptr(), (int)y.stride(0), M, N);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "muse_exl3_rot_out_bf16 launch failed");
}

void muse_exl3_mlp_bridge_fp8(
        torch::Tensor yp_g, torch::Tensor yp_u,
        torch::Tensor rsc_g, torch::Tensor rsc_u,
        torch::Tensor svg, torch::Tensor svu, torch::Tensor suh_d,
        torch::Tensor xh8_d, torch::Tensor rsc_d) {
    const at::cuda::OptionalCUDAGuard guard(yp_g.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(yp_g.dtype() == torch::kBFloat16 && yp_u.dtype() == torch::kBFloat16, "yp bf16");
    TORCH_CHECK(yp_g.dim() == 2 && yp_u.dim() == 2 && yp_g.sizes() == yp_u.sizes(), "yp shapes");
    TORCH_CHECK(yp_g.stride(1) == 1 && yp_u.stride(1) == 1 && yp_g.stride(0) % 4 == 0 && yp_u.stride(0) % 4 == 0, "yp strides");
    const int M = (int)yp_g.size(0), I = (int)yp_g.size(1);
    TORCH_CHECK(I % 128 == 0 && svg.numel() == I && svu.numel() == I && suh_d.numel() == I, "bridge width");
    TORCH_CHECK(rsc_g.numel() == M && rsc_u.numel() == M && rsc_d.numel() == M, "bridge scales");
    TORCH_CHECK(xh8_d.is_contiguous() && xh8_d.element_size() == 1 && xh8_d.numel() == (int64_t)M * I, "xh8_d");
    if (M == 0) return;
    const size_t smem = (size_t)I * sizeof(__half);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(mlp_bridge_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    mlp_bridge_fp8_kernel<<<dim3(M), 256, smem, st>>>(
        (const __nv_bfloat16*)yp_g.data_ptr(), (int)yp_g.stride(0),
        (const __nv_bfloat16*)yp_u.data_ptr(), (int)yp_u.stride(0),
        (const float*)rsc_g.data_ptr(), (const float*)rsc_u.data_ptr(),
        (const __half*)svg.data_ptr(), (const __half*)svu.data_ptr(),
        (const __half*)suh_d.data_ptr(),
        reinterpret_cast<uint8_t*>(xh8_d.data_ptr()),
        (float*)rsc_d.data_ptr(), M, I);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "muse_exl3_mlp_bridge_fp8 launch failed");
}
