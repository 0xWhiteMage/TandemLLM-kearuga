// ---------------------------------------------------------------------------------------------
// Cascade-3 SM121a direct mul1 -> FP8 E4M3 prefill kernels (Dense + Non-Gated ReLU^2 MoE).
//
// Algebraic property of EXL3 mul1 codebook: across all 65,536 16-bit trellis windows,
// Wi in [-3.453125, +3.34765625] -> Wi * 128.0 in [-442.0, +428.5] <= 448.0 (exact E4M3 finite
// range, exact inverse 1/128 = 0.0078125f, zero weight-side amax reduction).
//
// Part A: Dense EXL3 FP8 prefill (`exl3_recon_fp8_col`, `exl3_rot_in_fp8`, `exl3_rot_out_bf16`
//         with unpadded output tail support, and fused non-gated `exl3_relu2_bridge_fp8`).
// Part B: Direct compressed-to-FP8 grouped SM121a MoE (`mma.sync.aligned.m16n8k32.row.col
//         .f32.e4m3.e4m3.f32` decoding mul1*128 directly via dec2_x128 + 4-lane warp shuffle,
//         BM=128, BN=128, BK=64, ldmatrix.m8n8.x4 A loads, L2-pinned `(e, n_tile)` M-tile
//         grouping, exact logical tail masking `[logical_i .. I_pad)`, sequential BF16 pair
//         buffer + deterministic ascending-slot gather-combine).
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

constexpr float RSQRT128 = 0.08838834764831845f;
constexpr float INV128 = 0.0078125f;
constexpr int MOE_BM = 128;
constexpr int MOE_BN = 128;
constexpr int MOE_BK = 64;
constexpr int MOE_EP_ROWS = 64;
constexpr int MOE_OUT_STRIDE = 132;

struct FragB { uint32_t r[2]; };

__device__ __forceinline__ uint32_t fshift(const uint32_t b, const uint32_t a, int shift) {
    uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
    return (uint32_t)(merged >> shift);
}
#define FSHF_IMM(dst, lo, hi, imm) asm("shf.r.wrap.b32 %0, %1, %2, " #imm ";" : "=r"(dst) : "r"(lo), "r"(hi))
#define BFE16_IMM(dst, src, imm) asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))

// Fold exact x128.0 (+7 FP16 exponent shift) into mul1 decode constants:
// 0x1eee * 128 = 0x3aee, 0xc931 * 128 = 0xe531 (h in [1024, 2044] -> zero overflow, bit-exact).
__device__ __forceinline__ uint32_t dec2_x128(uint32_t w0, uint32_t w1) {
    uint32_t x0 = (w0 & 0xffffu) * 0x83DCD12Du;
    uint32_t x1 = (w1 & 0xffffu) * 0x83DCD12Du;
    uint32_t s0 = __dp4a(x0, 0x01010101u, 0x6400u);
    uint32_t s1 = __dp4a(x1, 0x01010101u, 0x6400u);
    __half2 h = __halves2half2(__ushort_as_half((unsigned short)s0), __ushort_as_half((unsigned short)s1));
    __half2 r = __hfma2(h, __half2half2(__ushort_as_half(0x3aee)), __half2half2(__ushort_as_half(0xe531)));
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
    frag.r[0] = dec2_x128(w0, w1);
    frag.r[1] = dec2_x128(w2, w3);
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
        frag.r[i] = dec2_x128(w0, w1);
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
    frag0.r[0] = dec2_x128(w0, w1); frag0.r[1] = dec2_x128(w2, w3);
    frag1.r[0] = dec2_x128(w4, w5); frag1.r[1] = dec2_x128(w6, w7);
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
    frag0.r[0] = dec2_x128(w0, w1); frag0.r[1] = dec2_x128(w2, w3);
    frag1.r[0] = dec2_x128(w4, w5); frag1.r[1] = dec2_x128(w6, w7);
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
    frag0.r[0] = dec2_x128(w0, w1); frag0.r[1] = dec2_x128(w2, w3);
    frag1.r[0] = dec2_x128(w4, w5); frag1.r[1] = dec2_x128(w6, w7);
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
    frag0.r[0] = dec2_x128(w[0], w[1]); frag0.r[1] = dec2_x128(w[2], w[3]);
    frag1.r[0] = dec2_x128(w[4], w[5]); frag1.r[1] = dec2_x128(w[6], w[7]);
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

__device__ __forceinline__ uint16_t h2_to_e4m3x2(uint32_t h2_bits) {
    __half2 h = *reinterpret_cast<const __half2*>(&h2_bits);
    __half2_raw raw = static_cast<__half2_raw>(h);
    return static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(raw, __NV_SATFINITE, __NV_E4M3));
}

// Direct register-level mul1*128 -> E4M3 decode into mma.m16n8k32 B-operand registers (zero SMEM!):
// For one 16x16 EXL3 tile, produces `b_lo` (columns 0..7) and `b_hi` (columns 8..15) holding
// 4 consecutive E4M3 weights at k = 4*(lane&3) + {0..3} for column (lane>>2) / (lane>>2)+8.
template <int KB>
__device__ __forceinline__ void dq_tile_e4m3_mma(
    const uint32_t* __restrict__ ptr,
    int lane,
    uint32_t& b_lo,
    uint32_t& b_hi
) {
    FragB f0, f1;
    dq_tile<KB>(ptr, lane * 8, f0, f1);
    const uint16_t p00 = h2_to_e4m3x2(f0.r[0]);
    const uint16_t p01 = h2_to_e4m3x2(f0.r[1]);
    const uint16_t p10 = h2_to_e4m3x2(f1.r[0]);
    const uint16_t p11 = h2_to_e4m3x2(f1.r[1]);

    const uint32_t w_lo = (uint32_t)p00 | ((uint32_t)p01 << 16);
    const uint32_t w_hi = (uint32_t)p10 | ((uint32_t)p11 << 16);

    const int base = lane & ~3;
    const int t4 = lane & 3;
    const int src_ev = base + ((t4 & 1) << 1);
    const int src_od = src_ev + 1;
    const uint32_t sel = (t4 < 2) ? 0x5410u : 0x7632u;

    const uint32_t ev_lo = __shfl_sync(0xffffffffu, w_lo, src_ev);
    const uint32_t od_lo = __shfl_sync(0xffffffffu, w_lo, src_od);
    b_lo = __byte_perm(ev_lo, od_lo, sel);

    const uint32_t ev_hi = __shfl_sync(0xffffffffu, w_hi, src_ev);
    const uint32_t od_hi = __shfl_sync(0xffffffffu, w_hi, src_od);
    b_hi = __byte_perm(ev_hi, od_hi, sel);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t smem_addr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
#endif
}

__device__ __forceinline__ void mma_fp8_m16n8k32(
    float* c,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#endif
}

__device__ __forceinline__ void cp_async16(void* smem, const void* glob) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(glob));
}

__device__ __forceinline__ void cp_async_16_z(void* smem, const void* glob, bool pred) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(glob), "r"(src_size));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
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

__device__ __forceinline__ float bfr(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

// =========================================================================
// PART A: Dense EXL3 FP8 Prefill + Non-Gated ReLU^2 Shared-Expert Bridge
// =========================================================================

// Direct mul1 -> FP8 E4M3 column-major slab reconstruction (`[N_seg, Kin]`, fixed scale 128.0).
// Grid: (N_seg / 128, Kin / 16), 8 warps (256 threads).
template <int KB>
__global__ void __launch_bounds__(256) exl3_recon_fp8_col_kernel(
    const uint32_t* __restrict__ T,
    int ldt,
    uint8_t* __restrict__ WI8,
    int Kin,
    int nt_off
) {
    constexpr int TW = tile_u32(KB);
    __shared__ __align__(16) uint32_t s_trellis[8][TW];
    __shared__ __align__(16) uint8_t s_tile[8][16][16];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int kt = (int)blockIdx.y;
    const int nt_local = (int)blockIdx.x * 8 + warp;
    const int nt_global = nt_off + nt_local;
    const uint32_t* src = T + ((size_t)kt * ldt + nt_global) * TW;
    for (int i = lane; i < TW; i += 32) s_trellis[warp][i] = src[i];
    __syncwarp();

    FragB f0, f1;
    dq_tile<KB>(s_trellis[warp], lane * 8, f0, f1);
    const uint16_t p00 = h2_to_e4m3x2(f0.r[0]);
    const uint16_t p01 = h2_to_e4m3x2(f0.r[1]);
    const uint16_t p10 = h2_to_e4m3x2(f1.r[0]);
    const uint16_t p11 = h2_to_e4m3x2(f1.r[1]);

    const int a = lane & 3, col = lane >> 2;
    *reinterpret_cast<uint16_t*>(&s_tile[warp][col][2 * a])         = p00;
    *reinterpret_cast<uint16_t*>(&s_tile[warp][col][2 * a + 8])     = p01;
    *reinterpret_cast<uint16_t*>(&s_tile[warp][col + 8][2 * a])     = p10;
    *reinterpret_cast<uint16_t*>(&s_tile[warp][col + 8][2 * a + 8]) = p11;
    __syncwarp();

    if (lane < 16) {
        const size_t n_row = (size_t)nt_local * 16 + lane;
        const uint4 v = *reinterpret_cast<const uint4*>(&s_tile[warp][lane][0]);
        *reinterpret_cast<uint4*>(WI8 + n_row * Kin + kt * 16) = v;
    }
}

// Fused WHT128 input rotation + per-row FP8 E4M3 quantization.
// Grid: (M, G) [M in 32-bit blockIdx.x], block 256, dynamic SMEM = Kin * sizeof(__half).
__global__ void __launch_bounds__(256) exl3_rot_in_fp8_kernel(
    const __nv_bfloat16* __restrict__ X,
    int ldx,
    const __half* __restrict__ SUH,
    uint8_t* __restrict__ XH8,
    float* __restrict__ ROW_SCALE,
    int M,
    int Kin
) {
    extern __shared__ __half sh_xh[];
    __shared__ float sh_wmax[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m = (int)blockIdx.x, g = (int)blockIdx.y;
    const int nblks = Kin >> 7;
    const __half* suh = SUH + (size_t)g * Kin;

    float tmax = 0.0f;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 xr = *reinterpret_cast<const uint2*>(X + (size_t)m * ldx + k);
        const uint2 sr = *reinterpret_cast<const uint2*>(suh + k);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sr.y);
        float v0 = __uint_as_float(xr.x << 16) * __low2float(s01);
        float v1 = __uint_as_float(xr.x & 0xffff0000u) * __high2float(s01);
        float v2 = __uint_as_float(xr.y << 16) * __low2float(s23);
        float v3 = __uint_as_float(xr.y & 0xffff0000u) * __high2float(s23);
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
        *reinterpret_cast<uint32_t*>(dst + k) = (uint32_t)p01 | ((uint32_t)p23 << 16);
    }
}

// BF16 inverse WHT128 output rotation supporting padded weights (`out_unpadded <= N`).
// Grid: (M, (N/128 + 3) / 4) [M in 32-bit blockIdx.x], block 128 (4 warps).
__global__ void __launch_bounds__(128) exl3_rot_out_bf16_kernel(
    const __nv_bfloat16* __restrict__ YP,
    int ldp,
    const float* __restrict__ ROW_SCALE,
    const __half* __restrict__ SVH,
    __nv_bfloat16* __restrict__ Y,
    int ldy,
    int M,
    int N,
    int out_unpadded
) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m = (int)blockIdx.x;
    const int blk = (int)blockIdx.y * 4 + warp;
    if (blk * 128 >= N || blk * 128 >= out_unpadded) return;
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

    __nv_bfloat16* y_row = Y + (size_t)m * ldy;
    const bool vec_ok = ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 7u) == 0);
    if (vec_ok && n + 4 <= out_unpadded) {
        __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1), o23 = __floats2bfloat162_rn(v2, v3);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(y_row + n) = o;
    } else {
        if (n + 0 < out_unpadded) y_row[n + 0] = __float2bfloat16_rn(v0);
        if (n + 1 < out_unpadded) y_row[n + 1] = __float2bfloat16_rn(v1);
        if (n + 2 < out_unpadded) y_row[n + 2] = __float2bfloat16_rn(v2);
        if (n + 3 < out_unpadded) y_row[n + 3] = __float2bfloat16_rn(v3);
    }
}

// Dedicated non-gated ReLU^2 shared-expert bridge:
//   WHT128(yp_up) * (rsc_up * RSQRT128) * svh_up -> bf16 -> ReLU^2 -> bf16
//   -> exact zeroing at [logical_i .. I) -> * suh_dn -> WHT128 * RSQRT128 -> per-row amax -> FP8 E4M3.
// Grid: (M,), block 256, dynamic SMEM = I * sizeof(__half).
__global__ void __launch_bounds__(256) exl3_relu2_bridge_fp8_kernel(
    const __nv_bfloat16* __restrict__ YP_UP,
    int ldu,
    const float* __restrict__ RSC_UP,
    const __half* __restrict__ SVH_UP,
    const __half* __restrict__ SUH_DN,
    uint8_t* __restrict__ XH8_DN,
    float* __restrict__ RSC_DN,
    int M,
    int I,
    int logical_i
) {
    extern __shared__ __half sh_xh[];
    __shared__ float sh_wmax[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m = (int)blockIdx.x;
    const int nblks = I >> 7;
    const float sc_u = RSC_UP[m] * RSQRT128;

    float tmax = 0.0f;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 ur = *reinterpret_cast<const uint2*>(YP_UP + (size_t)m * ldu + k);
        float u[4] = {
            __uint_as_float(ur.x << 16), __uint_as_float(ur.x & 0xffff0000u),
            __uint_as_float(ur.y << 16), __uint_as_float(ur.y & 0xffff0000u)
        };
        wht128(u[0], u[1], u[2], u[3], lane);

        const uint2 su_r = *reinterpret_cast<const uint2*>(SVH_UP + k);
        const uint2 sd_r = *reinterpret_cast<const uint2*>(SUH_DN + k);
        const __half2 su01 = *reinterpret_cast<const __half2*>(&su_r.x), su23 = *reinterpret_cast<const __half2*>(&su_r.y);
        const __half2 sd01 = *reinterpret_cast<const __half2*>(&sd_r.x), sd23 = *reinterpret_cast<const __half2*>(&sd_r.y);
        const float sv_u[4] = {__low2float(su01), __high2float(su01), __low2float(su23), __high2float(su23)};
        const float su_d[4] = {__low2float(sd01), __high2float(sd01), __low2float(sd23), __high2float(sd23)};

        float v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (k + q >= logical_i) {
                v[q] = 0.0f;
            } else {
                const float ub = bfr(u[q] * sc_u * sv_u[q]);
                const float rl = fmaxf(ub, 0.0f);
                const float ab = bfr(rl * rl);
                v[q] = ab * su_d[q];
            }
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
            RSC_DN[m] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = sh_wmax[0];
    uint8_t* dst = XH8_DN + (size_t)m * I;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 hr = *reinterpret_cast<const uint2*>(sh_xh + k);
        const __half2 h01 = *reinterpret_cast<const __half2*>(&hr.x);
        const __half2 h23 = *reinterpret_cast<const __half2*>(&hr.y);
        float2 f01 = make_float2(__low2float(h01) * inv_sc, __high2float(h01) * inv_sc);
        float2 f23 = make_float2(__low2float(h23) * inv_sc, __high2float(h23) * inv_sc);
        uint16_t p01 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f01, __NV_SATFINITE, __NV_E4M3));
        uint16_t p23 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f23, __NV_SATFINITE, __NV_E4M3));
        *reinterpret_cast<uint32_t*>(dst + k) = (uint32_t)p01 | ((uint32_t)p23 << 16);
    }
}

// =========================================================================
// PART B: Direct Compressed mul1 -> FP8 Grouped SM121a MoE Prefill
// =========================================================================

// 1-CTA SMEM counting sort + exclusive offsets + inclusive chunk-CTA scan + scatter.
// Supports E <= 2048 and arbitrary P (including P = 98,304 > 65,535), zero host sync.
__global__ void __launch_bounds__(256) moe_fp8_group_plan_kernel(
    const int* __restrict__ IDS,
    int P,
    int E,
    int bm_chunk,
    int* __restrict__ CNT,
    int* __restrict__ OFF,
    int* __restrict__ CTA_END,
    int* __restrict__ PAIR_OF_SORTED,
    int* __restrict__ EID_OF_SORTED,
    int* __restrict__ SORTED_OF_PAIR,
    __nv_bfloat16* __restrict__ YD_INV,
    int X_dim
) {
    extern __shared__ int smem_i[];
    int* sh_cnt = smem_i;          // [E]
    int* sh_cur = smem_i + E;      // [E]
    __shared__ int sh_has_inv;
    __shared__ int sh_wsum_off[8];
    __shared__ int sh_wsum_cta[8];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int e = tid; e < E; e += 256) sh_cnt[e] = 0;
    if (tid == 0) sh_has_inv = 0;
    __syncthreads();

    // Pass 1: histogram valid expert ids.
    for (int p = tid; p < P; p += 256) {
        const int e = IDS[p];
        if ((unsigned)e < (unsigned)E) {
            atomicAdd(&sh_cnt[e], 1);
        } else {
            atomicExch(&sh_has_inv, 1);
        }
    }
    __syncthreads();

    // Pass 2: tiled exclusive prefix sum for OFF[e] + inclusive prefix sum for CTA_END[e].
    int run_off = 0;
    int run_cta = 0;
    for (int base = 0; base < E; base += 256) {
        const int e = base + tid;
        const int c = (e < E) ? sh_cnt[e] : 0;
        const int nc = (c > 0) ? ((c + bm_chunk - 1) / bm_chunk) : 0;

        int vo = c;
        int vc = nc;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int no = __shfl_up_sync(0xffffffffu, vo, off);
            const int ncc = __shfl_up_sync(0xffffffffu, vc, off);
            if (lane >= off) { vo += no; vc += ncc; }
        }
        if (lane == 31) {
            sh_wsum_off[warp] = vo;
            sh_wsum_cta[warp] = vc;
        }
        __syncthreads();

        if (warp == 0) {
            int wo = (lane < 8) ? sh_wsum_off[lane] : 0;
            int wc = (lane < 8) ? sh_wsum_cta[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int no = __shfl_up_sync(0xffffffffu, wo, off);
                const int ncc = __shfl_up_sync(0xffffffffu, wc, off);
                if (lane >= off) { wo += no; wc += ncc; }
            }
            if (lane < 8) {
                sh_wsum_off[lane] = wo;
                sh_wsum_cta[lane] = wc;
            }
        }
        __syncthreads();

        const int w_excl_o = (warp > 0) ? sh_wsum_off[warp - 1] : 0;
        const int w_excl_c = (warp > 0) ? sh_wsum_cta[warp - 1] : 0;
        const int excl_o = run_off + w_excl_o + (vo - c);
        const int incl_c = run_cta + w_excl_c + vc;
        if (e < E) {
            CNT[e] = c;
            OFF[e] = excl_o;
            CTA_END[e] = incl_c;
            sh_cur[e] = excl_o;
        }
        run_off += sh_wsum_off[7];
        run_cta += sh_wsum_cta[7];
        __syncthreads();
    }
    if (tid == 0) OFF[E] = run_off;

    // Pass 3: scatter pair indices, expert ids, and inverse sorted_of_pair map.
    for (int p = tid; p < P; p += 256) {
        const int e = IDS[p];
        if ((unsigned)e < (unsigned)E) {
            const int r = atomicAdd(&sh_cur[e], 1);
            PAIR_OF_SORTED[r] = p;
            EID_OF_SORTED[r] = e;
            if (SORTED_OF_PAIR != nullptr) SORTED_OF_PAIR[p] = r;
        } else if (SORTED_OF_PAIR != nullptr) {
            SORTED_OF_PAIR[p] = -1;
        }
    }

    // Pass 4: zero invalid pair rows in yd_inv only if an invalid expert id occurred.
    if (sh_has_inv && YD_INV != nullptr) {
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        for (int p = 0; p < P; ++p) {
            if ((unsigned)IDS[p] >= (unsigned)E) {
                __nv_bfloat16* dst = YD_INV + (size_t)p * X_dim;
                for (int c = tid; c < X_dim; c += 256) dst[c] = z;
            }
        }
    }
}

// Gather + WHT128 rotate + per-row E4M3 quantize into expert-sorted activation buffer.
// Grid: (P,) [32-bit blockIdx.x, safe past 98,304], block 256, dynamic SMEM = X_dim * sizeof(__half).
__global__ void __launch_bounds__(256) rot_in_fp8_grouped_kernel(
    const __nv_bfloat16* __restrict__ X,
    int ldx,
    const int* __restrict__ PAIR_OF_SORTED,
    const int* __restrict__ EID_OF_SORTED,
    const int* __restrict__ OFF,
    const __half* __restrict__ UP_SUH,
    uint8_t* __restrict__ XH8,
    float* __restrict__ RSC,
    int E,
    int S,
    int X_dim
) {
    extern __shared__ __half sh_xh[];
    __shared__ float sh_wmax[8];
    const int r = (int)blockIdx.x;
    if (r >= OFF[E]) return;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int p = PAIR_OF_SORTED[r];
    const int tok = p / S;
    const int e = EID_OF_SORTED[r];
    const int nblks = X_dim >> 7;
    const __nv_bfloat16* x_row = X + (size_t)tok * ldx;
    const __half* suh = UP_SUH + (size_t)e * X_dim;

    float tmax = 0.0f;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 xr = *reinterpret_cast<const uint2*>(x_row + k);
        const uint2 sr = *reinterpret_cast<const uint2*>(suh + k);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sr.y);
        float v0 = __uint_as_float(xr.x << 16) * __low2float(s01);
        float v1 = __uint_as_float(xr.x & 0xffff0000u) * __high2float(s01);
        float v2 = __uint_as_float(xr.y << 16) * __low2float(s23);
        float v3 = __uint_as_float(xr.y & 0xffff0000u) * __high2float(s23);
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
            RSC[r] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = sh_wmax[0];
    uint8_t* dst = XH8 + (size_t)r * X_dim;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 hr = *reinterpret_cast<const uint2*>(sh_xh + k);
        const __half2 h01 = *reinterpret_cast<const __half2*>(&hr.x);
        const __half2 h23 = *reinterpret_cast<const __half2*>(&hr.y);
        float2 f01 = make_float2(__low2float(h01) * inv_sc, __high2float(h01) * inv_sc);
        float2 f23 = make_float2(__low2float(h23) * inv_sc, __high2float(h23) * inv_sc);
        uint16_t p01 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f01, __NV_SATFINITE, __NV_E4M3));
        uint16_t p23 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f23, __NV_SATFINITE, __NV_E4M3));
        *reinterpret_cast<uint32_t*>(dst + k) = (uint32_t)p01 | ((uint32_t)p23 << 16);
    }
}

// Fused MoE activation bridge (sorted order):
//   WHT128(yp_up) * (rsc_up * RSQRT128) * up_svh[e] -> bf16 -> ReLU^2 -> bf16
//   -> EXACT zeroing at [logical_i .. I_pad) (clears any poisoned up_svh/dn_suh tail)
//   -> * dn_suh[e] -> WHT128 * RSQRT128 -> per-row amax -> FP8 E4M3 xh8_dn + rsc_dn.
// Grid: (P,) [32-bit blockIdx.x, safe past 98,304], block 256, dynamic SMEM = I_pad * sizeof(__half).
__global__ void __launch_bounds__(256) moe_relu2_bridge_fp8_kernel(
    const __nv_bfloat16* __restrict__ YP_UP,
    const float* __restrict__ RSC_UP,
    const int* __restrict__ EID_OF_SORTED,
    const int* __restrict__ OFF,
    const __half* __restrict__ UP_SVH,
    const __half* __restrict__ DN_SUH,
    uint8_t* __restrict__ XH8_DN,
    float* __restrict__ RSC_DN,
    int E,
    int I_pad,
    int logical_i
) {
    extern __shared__ __half sh_xh[];
    __shared__ float sh_wmax[8];
    const int r = (int)blockIdx.x;
    if (r >= OFF[E]) return;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int e = EID_OF_SORTED[r];
    const int nblks = I_pad >> 7;
    const float sc_u = RSC_UP[r] * RSQRT128;
    const __half* svu = UP_SVH + (size_t)e * I_pad;
    const __half* sud = DN_SUH + (size_t)e * I_pad;

    float tmax = 0.0f;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 ur = *reinterpret_cast<const uint2*>(YP_UP + (size_t)r * I_pad + k);
        float u[4] = {
            __uint_as_float(ur.x << 16), __uint_as_float(ur.x & 0xffff0000u),
            __uint_as_float(ur.y << 16), __uint_as_float(ur.y & 0xffff0000u)
        };
        wht128(u[0], u[1], u[2], u[3], lane);

        const uint2 su_r = *reinterpret_cast<const uint2*>(svu + k);
        const uint2 sd_r = *reinterpret_cast<const uint2*>(sud + k);
        const __half2 su01 = *reinterpret_cast<const __half2*>(&su_r.x), su23 = *reinterpret_cast<const __half2*>(&su_r.y);
        const __half2 sd01 = *reinterpret_cast<const __half2*>(&sd_r.x), sd23 = *reinterpret_cast<const __half2*>(&sd_r.y);
        const float sv_u[4] = {__low2float(su01), __high2float(su01), __low2float(su23), __high2float(su23)};
        const float su_d[4] = {__low2float(sd01), __high2float(sd01), __low2float(sd23), __high2float(sd23)};

        float v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (k + q >= logical_i) {
                v[q] = 0.0f;
            } else {
                const float ub = bfr(u[q] * sc_u * sv_u[q]);
                const float rl = fmaxf(ub, 0.0f);
                const float ab = bfr(rl * rl);
                v[q] = ab * su_d[q];
            }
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
            RSC_DN[r] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = sh_wmax[0];
    uint8_t* dst = XH8_DN + (size_t)r * I_pad;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 hr = *reinterpret_cast<const uint2*>(sh_xh + k);
        const __half2 h01 = *reinterpret_cast<const __half2*>(&hr.x);
        const __half2 h23 = *reinterpret_cast<const __half2*>(&hr.y);
        float2 f01 = make_float2(__low2float(h01) * inv_sc, __high2float(h01) * inv_sc);
        float2 f23 = make_float2(__low2float(h23) * inv_sc, __high2float(h23) * inv_sc);
        uint16_t p01 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f01, __NV_SATFINITE, __NV_E4M3));
        uint16_t p23 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f23, __NV_SATFINITE, __NV_E4M3));
        *reinterpret_cast<uint32_t*>(dst + k) = (uint32_t)p01 | ((uint32_t)p23 << 16);
    }
}

// Direct compressed mul1*128 -> E4M3 grouped SM121a FP8 MMA kernel (BM=128, BN=128, BK=64).
// - 8 warps (256 threads): warp w owns EXL3 column tile (cb*8 + w) = 16 columns x 128 M-rows (MT=8).
// - Halves trellis decodes per MMA (16 mma.m16n8k32 per 2 dq_tile_e4m3_mma calls) and loads A tiles
//   via zero-bank-conflict software-pipelined `ldmatrix.sync.aligned.m8n8.x4.shared.b16`.
// - L2-pinned scheduling: all sibling CTAs for `(e, cb)` occupy consecutive `blockIdx.x` IDs and
//   each CTA loops over up to `m_per_cta` consecutive 128-row M-tiles of expert `e`.
// - `EPILOGUE_WHT == false` (Up-GEMM): writes raw `bf16(acc * INV128)` to sorted `Y [P, N]`.
// - `EPILOGUE_WHT == true` (Down-GEMM): flushes two 64-row passes through `sh_out[64][132]` (33.8 KB),
//   fuses `WHT128(acc) * (RSC[r] * RSQRT128 * INV128) * SVH[e, n]`, and writes BF16 sequentially to
//   `Y[r_sorted, :]` (when `DST == nullptr`) or scatters to `Y[DST[r_sorted], :]`.
template <int KB, bool EPILOGUE_WHT>
__global__ void __launch_bounds__(256) moe_exl3_fp8_grouped_kernel(
    const uint8_t* __restrict__ A,         // [P, K] E4M3 (expert-sorted)
    const uint32_t* __restrict__ W,        // [E, K/16, N/16, TW] compressed EXL3 slab
    const float* __restrict__ RSC,         // [P] FP32 (used when EPILOGUE_WHT)
    const __half* __restrict__ SVH,        // [E, N] FP16 (used when EPILOGUE_WHT)
    const int* __restrict__ CNT,           // [E]
    const int* __restrict__ OFF,           // [E + 1]
    const int* __restrict__ CTA_END,       // [E] inclusive scan of chunk CTAs per expert
    const int* __restrict__ DST,           // [P] orig pair index or nullptr for sequential write
    __nv_bfloat16* __restrict__ Y,         // [P, N] BF16
    int E,
    int K,
    int N,
    int m_per_cta
) {
    constexpr int TW = tile_u32(KB);
    constexpr int U4_PER_KT = (8 * TW) / 4;
    constexpr int STAGE_A_BYTES = MOE_BM * MOE_BK;   // 128 * 64 = 8192 B
    constexpr int STAGE_T_U32 = 4 * 8 * TW;

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    uint8_t* smA = dyn_smem;                                                // [2][128][64] = 16384 B
    uint32_t* smT = reinterpret_cast<uint32_t*>(dyn_smem + 2 * STAGE_A_BYTES);  // [2][4][8][TW]

    const int n_cb = N >> 7;  // N / 128
    const int bid = (int)blockIdx.x;
    const int q = bid / n_cb;
    const int total_chunks = CTA_END[E - 1];
    if (q >= total_chunks) return;

    // Binary search expert e such that CTA_END[e - 1] <= q < CTA_END[e].
    int lo = 0, hi = E - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (CTA_END[mid] > q) hi = mid;
        else lo = mid + 1;
    }
    const int e = lo;
    const int base_chunks = (e > 0) ? CTA_END[e - 1] : 0;
    const int n_chunks = CTA_END[e] - base_chunks;
    const int local = bid - base_chunks * n_cb;
    const int cb = local / n_chunks;
    const int chunk_idx = local - cb * n_chunks;

    const int cnt_e = CNT[e];
    const int off_e = OFF[e];
    const int bm_chunk = m_per_cta * MOE_BM;
    const int m_start = chunk_idx * bm_chunk;
    if (m_start >= cnt_e) return;
    const int m_end = min(cnt_e, m_start + bm_chunk);

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int group = lane >> 2; // 0..7
    const int t4 = lane & 3;     // 0..3

    const int KT_total = K >> 4;
    const int NT_total = N >> 4;
    const int K_BLKS = K >> 6;  // K / 64
    const uint32_t* W_e = W + (size_t)e * ((size_t)KT_total * NT_total * TW);

    // Preload SVH for this CTA's 128-column block once across all M-tiles (when EPILOGUE_WHT).
    float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f, sv3 = 0.0f;
    const int n_ep = cb * 128 + 4 * lane;
    if constexpr (EPILOGUE_WHT) {
        const uint2 sv = *reinterpret_cast<const uint2*>(SVH + (size_t)e * N + n_ep);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sv.y);
        sv0 = __low2float(s01); sv1 = __high2float(s01);
        sv2 = __low2float(s23); sv3 = __high2float(s23);
    }

    // Loop-invariant cp.async and ldmatrix.x4 address offsets (0-way SMEM bank conflicts).
    const int a_r0 = tid >> 2;
    const int a_r1 = a_r0 + 64;
    const int a_c16 = tid & 3;
    const int a_sw_c16 = a_c16 ^ ((a_r0 >> 1) & 3);
    const int t_kt_sub = warp >> 1;
    const int t_tid64 = ((warp & 1) << 5) | lane;

    const uint32_t smA_base_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smA));
    const int lane_r16 = lane & 15;
    const int lane_hi = lane >> 4;
    const int row_sw = (lane_r16 >> 1) & 3;
    const uint32_t ldm_ks0 = (uint32_t)(lane_r16 * 64 + ((lane_hi ^ row_sw) << 4));
    const uint32_t ldm_ks1 = (uint32_t)(lane_r16 * 64 + (((2 + lane_hi) ^ row_sw) << 4));

    for (int m0 = m_start; m0 < m_end; m0 += MOE_BM) {
        const int nr = min(MOE_BM, m_end - m0);
        float acc[8][2][4];
#pragma unroll
        for (int a = 0; a < 8; ++a)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[a][h][c] = 0.0f;

        auto issue_stage = [&](int k_blk, int stage) {
            uint8_t* smA_s = smA + stage * STAGE_A_BYTES;
            const int m_loc0 = m0 + a_r0;
            const bool ok0 = (m_loc0 < m_end);
            const uint8_t* a_gptr0 = ok0
                ? (A + (size_t)(off_e + m_loc0) * K + (size_t)k_blk * MOE_BK + a_c16 * 16)
                : A;
            cp_async_16_z(smA_s + a_r0 * 64 + (a_sw_c16 << 4), a_gptr0, ok0);

            const int m_loc1 = m0 + a_r1;
            const bool ok1 = (m_loc1 < m_end);
            const uint8_t* a_gptr1 = ok1
                ? (A + (size_t)(off_e + m_loc1) * K + (size_t)k_blk * MOE_BK + a_c16 * 16)
                : A;
            cp_async_16_z(smA_s + a_r1 * 64 + (a_sw_c16 << 4), a_gptr1, ok1);

            uint32_t* smT_s = smT + stage * STAGE_T_U32;
            const int kt = k_blk * 4 + t_kt_sub;
            const uint4* w_src = reinterpret_cast<const uint4*>(W_e + ((size_t)kt * NT_total + cb * 8) * TW);
            uint4* w_dst = reinterpret_cast<uint4*>(smT_s + t_kt_sub * (8 * TW));
            for (int i = t_tid64; i < U4_PER_KT; i += 64) {
                cp_async16(w_dst + i, w_src + i);
            }
            cp_commit();
        };

        issue_stage(0, 0);
        for (int k_blk = 0; k_blk < K_BLKS; ++k_blk) {
            const int cur = k_blk & 1;
            const int nxt = cur ^ 1;
            if (k_blk + 1 < K_BLKS) {
                issue_stage(k_blk + 1, nxt);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();

            const uint32_t smA_cur_u32 = smA_base_u32 + (uint32_t)(cur * STAGE_A_BYTES);
            const uint32_t* smT_cur = smT + cur * STAGE_T_U32;

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t* t_ptr0 = smT_cur + (ks * 2 + 0) * (8 * TW) + warp * TW;
                const uint32_t* t_ptr1 = smT_cur + (ks * 2 + 1) * (8 * TW) + warp * TW;
                const uint32_t smA_ks = smA_cur_u32 + (ks == 0 ? ldm_ks0 : ldm_ks1);

                // Overlap first ldmatrix.x4 latency behind both mul1*128->E4M3 trellis decodes.
                uint32_t ax[2][4];
                ldmatrix_x4(ax[0][0], ax[0][1], ax[0][2], ax[0][3], smA_ks);

                uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
                dq_tile_e4m3_mma<KB>(t_ptr0, lane, b0_lo, b0_hi);
                dq_tile_e4m3_mma<KB>(t_ptr1, lane, b1_lo, b1_hi);

#pragma unroll
                for (int a = 0; a < 8; ++a) {
                    if (a + 1 < 8) {
                        const int nxt_a = (a + 1) & 1;
                        ldmatrix_x4(ax[nxt_a][0], ax[nxt_a][1], ax[nxt_a][2], ax[nxt_a][3],
                                    smA_ks + (uint32_t)((a + 1) * 1024));
                    }
                    const int cur_a = a & 1;
                    mma_fp8_m16n8k32(acc[a][0], ax[cur_a][0], ax[cur_a][1], ax[cur_a][2], ax[cur_a][3], b0_lo, b1_lo);
                    mma_fp8_m16n8k32(acc[a][1], ax[cur_a][0], ax[cur_a][1], ax[cur_a][2], ax[cur_a][3], b0_hi, b1_hi);
                }
            }
            __syncthreads();
        }

        if constexpr (!EPILOGUE_WHT) {
            const int col_base = cb * 128 + warp * 16;
#pragma unroll
            for (int a = 0; a < 8; ++a) {
                const int r_lo = a * 16 + group;
                const int r_hi = r_lo + 8;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = col_base + h * 8 + t4 * 2;
                    if (r_lo < nr) {
                        const __nv_bfloat162 v = __floats2bfloat162_rn(acc[a][h][0] * INV128, acc[a][h][1] * INV128);
                        *reinterpret_cast<__nv_bfloat162*>(Y + (size_t)(off_e + m0 + r_lo) * N + col) = v;
                    }
                    if (r_hi < nr) {
                        const __nv_bfloat162 v = __floats2bfloat162_rn(acc[a][h][2] * INV128, acc[a][h][3] * INV128);
                        *reinterpret_cast<__nv_bfloat162*>(Y + (size_t)(off_e + m0 + r_hi) * N + col) = v;
                    }
                }
            }
        } else {
            float* sh_out = reinterpret_cast<float*>(dyn_smem);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row_off = half * MOE_EP_ROWS;
                if (row_off >= nr) break;
                const int nr_half = min(MOE_EP_ROWS, nr - row_off);
#pragma unroll
                for (int ai = 0; ai < 4; ++ai) {
                    const int a = half * 4 + ai;
                    const int r_lo = ai * 16 + group;
                    const int r_hi = r_lo + 8;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = warp * 16 + h * 8 + t4 * 2;
                        sh_out[r_lo * MOE_OUT_STRIDE + col + 0] = acc[a][h][0];
                        sh_out[r_lo * MOE_OUT_STRIDE + col + 1] = acc[a][h][1];
                        sh_out[r_hi * MOE_OUT_STRIDE + col + 0] = acc[a][h][2];
                        sh_out[r_hi * MOE_OUT_STRIDE + col + 1] = acc[a][h][3];
                    }
                }
                __syncthreads();

                for (int m = warp; m < nr_half; m += 8) {
                    const float* rr = sh_out + m * MOE_OUT_STRIDE + 4 * lane;
                    float v0 = rr[0], v1 = rr[1], v2 = rr[2], v3 = rr[3];
                    wht128(v0, v1, v2, v3, lane);
                    const int r_sorted = off_e + m0 + row_off + m;
                    const float sc = RSC[r_sorted] * (RSQRT128 * INV128);
                    v0 = v0 * sc * sv0;
                    v1 = v1 * sc * sv1;
                    v2 = v2 * sc * sv2;
                    v3 = v3 * sc * sv3;
                    __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1);
                    __nv_bfloat162 o23 = __floats2bfloat162_rn(v2, v3);
                    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
                    const size_t dst_row = DST ? (size_t)DST[r_sorted] : (size_t)r_sorted;
                    *reinterpret_cast<uint2*>(Y + dst_row * N + n_ep) = o;
                }
                __syncthreads();
            }
        }
    }
}

// Deterministic ascending-expert-ID FP32 weighted combine with `fmaf` (matching `fn_kernels`
// combine arithmetic & slot-permutation invariance) from BF16 pair-ordered or expert-sorted buffers.
// Grid: (T, (X + 511) / 512) [T in 32-bit blockIdx.x], block 128 (4 BF16 elems per thread).
__global__ void __launch_bounds__(128) moe_combine_bf16_to_bf16_kernel(
    const __nv_bfloat16* __restrict__ YD,
    const int* __restrict__ IDS,
    const int* __restrict__ SORTED_OF_PAIR,
    const float* __restrict__ WTS,
    __nv_bfloat16* __restrict__ OUT,
    int T,
    int S,
    int X,
    int E
) {
    const int t = (int)blockIdx.x;
    const int c = (int)blockIdx.y * 512 + (int)threadIdx.x * 4;
    if (t >= T) return;

    __shared__ int sh_ord[64];
    const int* ids_t = IDS + (size_t)t * S;
    if ((int)threadIdx.x < S) {
        const int tid = (int)threadIdx.x;
        const int e = ids_t[tid];
        int r = 0;
        for (int s = 0; s < S; ++s) {
            const int es = ids_t[s];
            r += (es < e) || (es == e && s < tid);
        }
        sh_ord[r] = tid;
    }
    __syncthreads();
    if (c >= X) return;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const bool vec_ok = ((X & 3) == 0) && (c + 4 <= X);
    for (int rk = 0; rk < S; ++rk) {
        const int s = sh_ord[rk];
        const size_t pair_idx = (size_t)t * S + s;
        size_t row_idx;
        if (SORTED_OF_PAIR != nullptr) {
            const int r = SORTED_OF_PAIR[pair_idx];
            if (r < 0) continue;
            row_idx = (size_t)r;
        } else {
            if (E > 0) {
                const int e = ids_t[s];
                if ((unsigned)e >= (unsigned)E) continue;
            }
            row_idx = pair_idx;
        }
        const float w = WTS[pair_idx];
        const __nv_bfloat16* row = YD + row_idx * X + c;
        if (vec_ok) {
            const uint2 r = *reinterpret_cast<const uint2*>(row);
            a0 = fmaf(__uint_as_float(r.x << 16), w, a0);
            a1 = fmaf(__uint_as_float(r.x & 0xffff0000u), w, a1);
            a2 = fmaf(__uint_as_float(r.y << 16), w, a2);
            a3 = fmaf(__uint_as_float(r.y & 0xffff0000u), w, a3);
        } else {
            if (c + 0 < X) a0 = fmaf(__bfloat162float(row[0]), w, a0);
            if (c + 1 < X) a1 = fmaf(__bfloat162float(row[1]), w, a1);
            if (c + 2 < X) a2 = fmaf(__bfloat162float(row[2]), w, a2);
            if (c + 3 < X) a3 = fmaf(__bfloat162float(row[3]), w, a3);
        }
    }

    __nv_bfloat16* dst = OUT + (size_t)t * X + c;
    if (vec_ok) {
        __nv_bfloat162 o01 = __floats2bfloat162_rn(a0, a1);
        __nv_bfloat162 o23 = __floats2bfloat162_rn(a2, a3);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(dst) = o;
    } else {
        if (c + 0 < X) dst[0] = __float2bfloat16_rn(a0);
        if (c + 1 < X) dst[1] = __float2bfloat16_rn(a1);
        if (c + 2 < X) dst[2] = __float2bfloat16_rn(a2);
        if (c + 3 < X) dst[3] = __float2bfloat16_rn(a3);
    }
}

template <int KB, bool EPILOGUE_WHT>
void launch_moe_exl3_fp8(
    const uint8_t* A, const uint32_t* W, const float* RSC, const __half* SVH,
    const int* CNT, const int* OFF, const int* CTA_END, const int* DST,
    __nv_bfloat16* Y, int E, int K, int N, int grid_x, int m_per_cta, cudaStream_t st
) {
    constexpr int TW = tile_u32(KB);
    const size_t main_smem = (size_t)(2 * MOE_BM * MOE_BK) + (size_t)(2 * 4 * 8 * TW) * sizeof(uint32_t);
    const size_t ep_smem = EPILOGUE_WHT ? ((size_t)MOE_EP_ROWS * MOE_OUT_STRIDE * sizeof(float)) : 0;
    const size_t smem = main_smem > ep_smem ? main_smem : ep_smem;
    auto kern = moe_exl3_fp8_grouped_kernel<KB, EPILOGUE_WHT>;
    if (smem > 48 * 1024) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    }
    kern<<<dim3(grid_x), 256, smem, st>>>(A, W, RSC, SVH, CNT, OFF, CTA_END, DST, Y, E, K, N, m_per_cta);
}

template <bool EPILOGUE_WHT>
void dispatch_moe_exl3_fp8(
    int kb, const uint8_t* A, const uint32_t* W, const float* RSC, const __half* SVH,
    const int* CNT, const int* OFF, const int* CTA_END, const int* DST,
    __nv_bfloat16* Y, int E, int K, int N, int grid_x, int m_per_cta, cudaStream_t st
) {
    switch (kb) {
        case 2:  launch_moe_exl3_fp8<2,  EPILOGUE_WHT>(A, W, RSC, SVH, CNT, OFF, CTA_END, DST, Y, E, K, N, grid_x, m_per_cta, st); break;
        case 3:  launch_moe_exl3_fp8<3,  EPILOGUE_WHT>(A, W, RSC, SVH, CNT, OFF, CTA_END, DST, Y, E, K, N, grid_x, m_per_cta, st); break;
        case 4:  launch_moe_exl3_fp8<4,  EPILOGUE_WHT>(A, W, RSC, SVH, CNT, OFF, CTA_END, DST, Y, E, K, N, grid_x, m_per_cta, st); break;
        case 5:  launch_moe_exl3_fp8<5,  EPILOGUE_WHT>(A, W, RSC, SVH, CNT, OFF, CTA_END, DST, Y, E, K, N, grid_x, m_per_cta, st); break;
        case 6:  launch_moe_exl3_fp8<6,  EPILOGUE_WHT>(A, W, RSC, SVH, CNT, OFF, CTA_END, DST, Y, E, K, N, grid_x, m_per_cta, st); break;
        case 7:  launch_moe_exl3_fp8<7,  EPILOGUE_WHT>(A, W, RSC, SVH, CNT, OFF, CTA_END, DST, Y, E, K, N, grid_x, m_per_cta, st); break;
        case 8:  launch_moe_exl3_fp8<8,  EPILOGUE_WHT>(A, W, RSC, SVH, CNT, OFF, CTA_END, DST, Y, E, K, N, grid_x, m_per_cta, st); break;
        case 15: launch_moe_exl3_fp8<15, EPILOGUE_WHT>(A, W, RSC, SVH, CNT, OFF, CTA_END, DST, Y, E, K, N, grid_x, m_per_cta, st); break;
        case 25: launch_moe_exl3_fp8<25, EPILOGUE_WHT>(A, W, RSC, SVH, CNT, OFF, CTA_END, DST, Y, E, K, N, grid_x, m_per_cta, st); break;
        case 35: launch_moe_exl3_fp8<35, EPILOGUE_WHT>(A, W, RSC, SVH, CNT, OFF, CTA_END, DST, Y, E, K, N, grid_x, m_per_cta, st); break;
        default: TORCH_CHECK(false, "moe_exl3_fp8_grouped: unsupported kb ", kb);
    }
}

}  // namespace

// =========================================================================
// Host Launchers
// =========================================================================

void exl3_recon_fp8_col(torch::Tensor t, torch::Tensor wi8, int64_t kb, int64_t n0) {
    const at::cuda::OptionalCUDAGuard guard(t.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(t.is_cuda() && t.dtype() == torch::kInt16 && t.dim() == 3 && t.stride(2) == 1 && t.stride(1) == t.size(2), "trellis");
    TORCH_CHECK(wi8.is_contiguous() && wi8.dim() == 2 && wi8.element_size() == 1, "wi8 [N_seg, Kin] fp8/u8");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(wi8.data_ptr()) % 16 == 0, "wi8 16B align");
    const int Kin = (int)t.size(0) * 16;
    const int n_seg = (int)wi8.size(0);
    const int ldt = (int)(t.stride(0) / t.stride(1));
    TORCH_CHECK(wi8.size(1) == Kin && n_seg % 128 == 0 && n0 % 128 == 0, "recon_fp8 shapes");
    dim3 grid(n_seg / 128, Kin / 16);
    uint8_t* out = reinterpret_cast<uint8_t*>(wi8.data_ptr());
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(t.data_ptr());
    const int nt_off = (int)(n0 / 16);
    switch (kb) {
        case 2:  exl3_recon_fp8_col_kernel<2><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 3:  exl3_recon_fp8_col_kernel<3><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 4:  exl3_recon_fp8_col_kernel<4><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 5:  exl3_recon_fp8_col_kernel<5><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 6:  exl3_recon_fp8_col_kernel<6><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 7:  exl3_recon_fp8_col_kernel<7><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 8:  exl3_recon_fp8_col_kernel<8><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 15: exl3_recon_fp8_col_kernel<15><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 25: exl3_recon_fp8_col_kernel<25><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 35: exl3_recon_fp8_col_kernel<35><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        default: TORCH_CHECK(false, "exl3_recon_fp8_col: unsupported kb ", kb);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_rot_in_fp8(torch::Tensor x, torch::Tensor suh, torch::Tensor xh8, torch::Tensor row_scale) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0, "x bf16");
    const int M = (int)x.size(0), Kin = (int)x.size(1), G = (int)suh.size(0);
    TORCH_CHECK(Kin % 128 == 0 && suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.size(1) == Kin, "suh");
    TORCH_CHECK(xh8.is_contiguous() && xh8.element_size() == 1 && xh8.numel() == (int64_t)G * M * Kin, "xh8");
    TORCH_CHECK(row_scale.dtype() == torch::kFloat && row_scale.is_contiguous() && row_scale.numel() == (int64_t)G * M, "row_scale");
    if (M == 0) return;
    const size_t smem = (size_t)Kin * sizeof(__half);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(exl3_rot_in_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    exl3_rot_in_fp8_kernel<<<dim3(M, G), 256, smem, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), (int)x.stride(0),
        reinterpret_cast<const __half*>(suh.data_ptr<at::Half>()),
        reinterpret_cast<uint8_t*>(xh8.data_ptr()),
        row_scale.data_ptr<float>(), M, Kin);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_rot_out_bf16(torch::Tensor yp, torch::Tensor row_scale, torch::Tensor svh, torch::Tensor y, int64_t out_unpadded) {
    const at::cuda::OptionalCUDAGuard guard(yp.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(yp.is_cuda() && yp.dtype() == torch::kBFloat16 && yp.dim() == 2 && yp.stride(1) == 1 && yp.stride(0) % 4 == 0, "yp bf16");
    TORCH_CHECK(y.dtype() == torch::kBFloat16 && y.dim() == 2 && y.stride(1) == 1, "y bf16");
    const int M = (int)yp.size(0), N = (int)yp.size(1);
    const int unp = (out_unpadded > 0) ? (int)out_unpadded : N;
    TORCH_CHECK(row_scale.dtype() == torch::kFloat && row_scale.is_contiguous() && row_scale.numel() == M, "row_scale");
    TORCH_CHECK(N % 128 == 0 && unp > 0 && unp <= N && y.size(0) == M && y.size(1) >= unp, "rot_out shapes");
    TORCH_CHECK(svh.dtype() == torch::kHalf && svh.is_contiguous() && svh.numel() == N, "svh");
    if (M == 0) return;
    exl3_rot_out_bf16_kernel<<<dim3(M, (N / 128 + 3) / 4), 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(yp.data_ptr<at::BFloat16>()), (int)yp.stride(0),
        row_scale.data_ptr<float>(),
        reinterpret_cast<const __half*>(svh.data_ptr<at::Half>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()), (int)y.stride(0), M, N, unp);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_relu2_bridge_fp8(
    torch::Tensor yp_up, torch::Tensor rsc_up,
    torch::Tensor svh_up, torch::Tensor suh_dn,
    torch::Tensor xh8_dn, torch::Tensor rsc_dn,
    int64_t logical_i
) {
    const at::cuda::OptionalCUDAGuard guard(yp_up.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(yp_up.is_cuda() && yp_up.dtype() == torch::kBFloat16 && yp_up.dim() == 2 && yp_up.stride(1) == 1 && yp_up.stride(0) % 4 == 0, "yp_up bf16");
    const int M = (int)yp_up.size(0), I = (int)yp_up.size(1);
    const int li = (logical_i > 0) ? (int)logical_i : I;
    TORCH_CHECK(I % 128 == 0 && li > 0 && li <= I && svh_up.numel() == I && suh_dn.numel() == I, "bridge width");
    TORCH_CHECK(svh_up.dtype() == torch::kHalf && svh_up.is_contiguous() && suh_dn.dtype() == torch::kHalf && suh_dn.is_contiguous(), "bridge svh/suh");
    TORCH_CHECK(rsc_up.dtype() == torch::kFloat && rsc_up.is_contiguous() && rsc_up.numel() == M, "rsc_up");
    TORCH_CHECK(rsc_dn.dtype() == torch::kFloat && rsc_dn.is_contiguous() && rsc_dn.numel() == M, "rsc_dn");
    TORCH_CHECK(xh8_dn.is_contiguous() && xh8_dn.element_size() == 1 && xh8_dn.numel() == (int64_t)M * I, "xh8_dn");
    if (M == 0) return;
    const size_t smem = (size_t)I * sizeof(__half);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(exl3_relu2_bridge_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    exl3_relu2_bridge_fp8_kernel<<<dim3(M), 256, smem, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(yp_up.data_ptr<at::BFloat16>()), (int)yp_up.stride(0),
        rsc_up.data_ptr<float>(),
        reinterpret_cast<const __half*>(svh_up.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(suh_dn.data_ptr<at::Half>()),
        reinterpret_cast<uint8_t*>(xh8_dn.data_ptr()),
        rsc_dn.data_ptr<float>(), M, I, li);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_fp8_group_plan(
    torch::Tensor ids_flat, int64_t E, int64_t bm_chunk,
    torch::Tensor cnt, torch::Tensor off, torch::Tensor cta_end,
    torch::Tensor pair_of_sorted, torch::Tensor eid_of_sorted,
    c10::optional<torch::Tensor> sorted_of_pair,
    c10::optional<torch::Tensor> yd_inv
) {
    const at::cuda::OptionalCUDAGuard guard(ids_flat.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int P = (int)ids_flat.numel();
    TORCH_CHECK(ids_flat.is_cuda() && ids_flat.dtype() == torch::kInt && ids_flat.is_contiguous(), "ids_flat int32");
    TORCH_CHECK(E >= 1 && E <= 2048 && bm_chunk >= 1, "E in 1..2048, bm_chunk >= 1");
    TORCH_CHECK(cnt.dtype() == torch::kInt && cnt.is_contiguous() && cnt.numel() == E, "cnt");
    TORCH_CHECK(off.dtype() == torch::kInt && off.is_contiguous() && off.numel() == E + 1, "off");
    TORCH_CHECK(cta_end.dtype() == torch::kInt && cta_end.is_contiguous() && cta_end.numel() == E, "cta_end");
    TORCH_CHECK(pair_of_sorted.dtype() == torch::kInt && pair_of_sorted.is_contiguous() && pair_of_sorted.numel() >= P, "pair_of_sorted");
    TORCH_CHECK(eid_of_sorted.dtype() == torch::kInt && eid_of_sorted.is_contiguous() && eid_of_sorted.numel() >= P, "eid_of_sorted");

    int* sop_ptr = nullptr;
    if (sorted_of_pair.has_value() && sorted_of_pair->defined()) {
        TORCH_CHECK(sorted_of_pair->dtype() == torch::kInt && sorted_of_pair->is_contiguous() && sorted_of_pair->numel() >= P, "sorted_of_pair");
        sop_ptr = sorted_of_pair->data_ptr<int>();
    }
    __nv_bfloat16* yd_ptr = nullptr;
    int X_dim = 0;
    if (yd_inv.has_value() && yd_inv->defined()) {
        TORCH_CHECK(yd_inv->dtype() == torch::kBFloat16 && yd_inv->is_contiguous() && yd_inv->dim() == 2 && yd_inv->size(0) == P, "yd_inv bf16 [P, X]");
        yd_ptr = reinterpret_cast<__nv_bfloat16*>(yd_inv->data_ptr<at::BFloat16>());
        X_dim = (int)yd_inv->size(1);
    }
    const size_t smem = (size_t)(2 * E) * sizeof(int);
    moe_fp8_group_plan_kernel<<<1, 256, smem, st>>>(
        ids_flat.data_ptr<int>(), P, (int)E, (int)bm_chunk,
        cnt.data_ptr<int>(), off.data_ptr<int>(), cta_end.data_ptr<int>(),
        pair_of_sorted.data_ptr<int>(), eid_of_sorted.data_ptr<int>(),
        sop_ptr, yd_ptr, X_dim);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rot_in_fp8_grouped(
    torch::Tensor x,
    torch::Tensor pair_of_sorted, torch::Tensor eid_of_sorted, torch::Tensor off,
    torch::Tensor up_suh,
    torch::Tensor xh8, torch::Tensor rsc,
    int64_t S
) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0, "x bf16 [T, X]");
    const int P = (int)pair_of_sorted.numel();
    const int E = (int)up_suh.size(0);
    const int X_dim = (int)x.size(1);
    TORCH_CHECK(X_dim % 128 == 0 && up_suh.dtype() == torch::kHalf && up_suh.is_contiguous() && up_suh.size(1) == X_dim, "up_suh");
    TORCH_CHECK(off.dtype() == torch::kInt && off.is_contiguous() && off.numel() == E + 1, "off");
    TORCH_CHECK(xh8.is_contiguous() && xh8.element_size() == 1 && xh8.numel() == (int64_t)P * X_dim, "xh8");
    TORCH_CHECK(rsc.dtype() == torch::kFloat && rsc.is_contiguous() && rsc.numel() == P, "rsc");
    if (P == 0) return;
    const size_t smem = (size_t)X_dim * sizeof(__half);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(rot_in_fp8_grouped_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    rot_in_fp8_grouped_kernel<<<dim3(P), 256, smem, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), (int)x.stride(0),
        pair_of_sorted.data_ptr<int>(), eid_of_sorted.data_ptr<int>(), off.data_ptr<int>(),
        reinterpret_cast<const __half*>(up_suh.data_ptr<at::Half>()),
        reinterpret_cast<uint8_t*>(xh8.data_ptr()), rsc.data_ptr<float>(),
        E, (int)S, X_dim);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_exl3_up_fp8_grouped(
    torch::Tensor xh8, torch::Tensor up_tr,
    torch::Tensor cnt, torch::Tensor off, torch::Tensor cta_end,
    torch::Tensor yp_up,
    int64_t kb, int64_t m_per_cta
) {
    const at::cuda::OptionalCUDAGuard guard(xh8.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(xh8.is_cuda() && xh8.is_contiguous() && xh8.dim() == 2 && xh8.element_size() == 1, "xh8 [P, K] e4m3");
    TORCH_CHECK(up_tr.is_contiguous() && up_tr.dtype() == torch::kInt16 && up_tr.dim() == 4, "up_tr [E, KT, NT, TW]");
    TORCH_CHECK(yp_up.is_contiguous() && yp_up.dtype() == torch::kBFloat16 && yp_up.dim() == 2, "yp_up [P, N] bf16");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(xh8.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(up_tr.data_ptr()) % 16 == 0, "16B align");
    const int P = (int)xh8.size(0);
    const int E = (int)up_tr.size(0);
    const int K = (int)up_tr.size(1) * 16;
    const int N = (int)up_tr.size(2) * 16;
    TORCH_CHECK(K % 128 == 0 && N % 128 == 0 && xh8.size(1) == K && yp_up.size(0) == P && yp_up.size(1) == N, "up shapes");
    TORCH_CHECK(up_tr.size(3) == 2 * tile_u32((int)kb), "up_tr tile width mismatch");
    TORCH_CHECK(m_per_cta >= 1, "m_per_cta >= 1");
    if (P == 0) return;

    const int bm_chunk = (int)m_per_cta * MOE_BM;
    const int u_chunks = P / bm_chunk + E;
    const int grid_x = u_chunks * (N >> 7);
    dispatch_moe_exl3_fp8<false>(
        (int)kb,
        reinterpret_cast<const uint8_t*>(xh8.data_ptr()),
        reinterpret_cast<const uint32_t*>(up_tr.data_ptr()),
        nullptr, nullptr,
        cnt.data_ptr<int>(), off.data_ptr<int>(), cta_end.data_ptr<int>(), nullptr,
        reinterpret_cast<__nv_bfloat16*>(yp_up.data_ptr<at::BFloat16>()),
        E, K, N, grid_x, (int)m_per_cta, st);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_relu2_bridge_fp8(
    torch::Tensor yp_up, torch::Tensor rsc_up,
    torch::Tensor eid_of_sorted, torch::Tensor off,
    torch::Tensor up_svh, torch::Tensor dn_suh,
    torch::Tensor xh8_dn, torch::Tensor rsc_dn,
    int64_t logical_i
) {
    const at::cuda::OptionalCUDAGuard guard(yp_up.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(yp_up.is_cuda() && yp_up.dtype() == torch::kBFloat16 && yp_up.is_contiguous() && yp_up.dim() == 2, "yp_up bf16 [P, I]");
    const int P = (int)yp_up.size(0), I_pad = (int)yp_up.size(1), E = (int)up_svh.size(0);
    const int li = (logical_i > 0) ? (int)logical_i : I_pad;
    TORCH_CHECK(I_pad % 128 == 0 && li > 0 && li <= I_pad, "I_pad / logical_i");
    TORCH_CHECK(up_svh.dtype() == torch::kHalf && up_svh.is_contiguous() && up_svh.size(1) == I_pad, "up_svh");
    TORCH_CHECK(dn_suh.dtype() == torch::kHalf && dn_suh.is_contiguous() && dn_suh.size(0) == E && dn_suh.size(1) == I_pad, "dn_suh");
    TORCH_CHECK(xh8_dn.is_contiguous() && xh8_dn.element_size() == 1 && xh8_dn.numel() == (int64_t)P * I_pad, "xh8_dn");
    TORCH_CHECK(rsc_up.dtype() == torch::kFloat && rsc_up.is_contiguous() && rsc_up.numel() == P, "rsc_up");
    TORCH_CHECK(rsc_dn.dtype() == torch::kFloat && rsc_dn.is_contiguous() && rsc_dn.numel() == P, "rsc_dn");
    if (P == 0) return;

    const size_t smem = (size_t)I_pad * sizeof(__half);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(moe_relu2_bridge_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    moe_relu2_bridge_fp8_kernel<<<dim3(P), 256, smem, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(yp_up.data_ptr<at::BFloat16>()),
        rsc_up.data_ptr<float>(),
        eid_of_sorted.data_ptr<int>(), off.data_ptr<int>(),
        reinterpret_cast<const __half*>(up_svh.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(dn_suh.data_ptr<at::Half>()),
        reinterpret_cast<uint8_t*>(xh8_dn.data_ptr()),
        rsc_dn.data_ptr<float>(), E, I_pad, li);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_exl3_dn_fp8_grouped(
    torch::Tensor xh8, torch::Tensor dn_tr,
    torch::Tensor rsc_dn, torch::Tensor dn_svh,
    torch::Tensor cnt, torch::Tensor off, torch::Tensor cta_end,
    c10::optional<torch::Tensor> pair_of_sorted,
    torch::Tensor yd_pair,
    int64_t kb, int64_t m_per_cta
) {
    const at::cuda::OptionalCUDAGuard guard(xh8.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(xh8.is_cuda() && xh8.is_contiguous() && xh8.dim() == 2 && xh8.element_size() == 1, "xh8 [P, K] e4m3");
    TORCH_CHECK(dn_tr.is_contiguous() && dn_tr.dtype() == torch::kInt16 && dn_tr.dim() == 4, "dn_tr [E, KT, NT, TW]");
    TORCH_CHECK(yd_pair.is_contiguous() && yd_pair.dtype() == torch::kBFloat16 && yd_pair.dim() == 2, "yd_pair [P, N] bf16");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(xh8.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(dn_tr.data_ptr()) % 16 == 0, "16B align");
    const int P = (int)xh8.size(0);
    const int E = (int)dn_tr.size(0);
    const int K = (int)dn_tr.size(1) * 16;
    const int N = (int)dn_tr.size(2) * 16;
    TORCH_CHECK(K % 128 == 0 && N % 128 == 0 && xh8.size(1) == K && yd_pair.size(0) == P && yd_pair.size(1) == N, "dn shapes");
    TORCH_CHECK(dn_tr.size(3) == 2 * tile_u32((int)kb), "dn_tr tile width mismatch");
    TORCH_CHECK(rsc_dn.dtype() == torch::kFloat && rsc_dn.is_contiguous() && rsc_dn.numel() == P, "rsc_dn");
    TORCH_CHECK(dn_svh.dtype() == torch::kHalf && dn_svh.is_contiguous() && dn_svh.size(0) == E && dn_svh.size(1) == N, "dn_svh");
    TORCH_CHECK(m_per_cta >= 1, "m_per_cta >= 1");
    const int* dst_ptr = nullptr;
    if (pair_of_sorted.has_value() && pair_of_sorted->defined()) {
        TORCH_CHECK(pair_of_sorted->dtype() == torch::kInt && pair_of_sorted->is_contiguous() && pair_of_sorted->numel() >= P, "pair_of_sorted");
        dst_ptr = pair_of_sorted->data_ptr<int>();
    }
    if (P == 0) return;

    const int bm_chunk = (int)m_per_cta * MOE_BM;
    const int u_chunks = P / bm_chunk + E;
    const int grid_x = u_chunks * (N >> 7);
    dispatch_moe_exl3_fp8<true>(
        (int)kb,
        reinterpret_cast<const uint8_t*>(xh8.data_ptr()),
        reinterpret_cast<const uint32_t*>(dn_tr.data_ptr()),
        rsc_dn.data_ptr<float>(),
        reinterpret_cast<const __half*>(dn_svh.data_ptr<at::Half>()),
        cnt.data_ptr<int>(), off.data_ptr<int>(), cta_end.data_ptr<int>(),
        dst_ptr,
        reinterpret_cast<__nv_bfloat16*>(yd_pair.data_ptr<at::BFloat16>()),
        E, K, N, grid_x, (int)m_per_cta, st);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_combine_bf16_to_bf16(
    torch::Tensor yd_pair, torch::Tensor ids, torch::Tensor wts,
    torch::Tensor out, int64_t E,
    c10::optional<torch::Tensor> sorted_of_pair
) {
    const at::cuda::OptionalCUDAGuard guard(yd_pair.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(yd_pair.is_cuda() && yd_pair.dtype() == torch::kBFloat16 && yd_pair.is_contiguous() && yd_pair.dim() == 2, "yd_pair bf16 [T*S, X]");
    TORCH_CHECK(wts.dtype() == torch::kFloat && wts.is_contiguous() && wts.dim() == 2, "wts fp32 [T, S]");
    TORCH_CHECK(out.dtype() == torch::kBFloat16 && out.is_contiguous() && out.dim() == 2, "out bf16 [T, X]");
    const int T = (int)wts.size(0), S = (int)wts.size(1), X = (int)yd_pair.size(1);
    TORCH_CHECK(S >= 0 && S <= 64, "moe_combine_bf16_to_bf16 requires 0 <= S <= 64");
    TORCH_CHECK(yd_pair.size(0) == (int64_t)T * S && out.size(0) == T && out.size(1) == X, "combine shapes");
    TORCH_CHECK(ids.dtype() == torch::kInt && ids.is_contiguous() && ids.numel() == (int64_t)T * S, "ids int32 [T, S]");
    const int* sop_ptr = nullptr;
    if (sorted_of_pair.has_value() && sorted_of_pair->defined()) {
        TORCH_CHECK(sorted_of_pair->dtype() == torch::kInt && sorted_of_pair->is_contiguous() && sorted_of_pair->numel() == (int64_t)T * S, "sorted_of_pair int32 [T*S]");
        sop_ptr = sorted_of_pair->data_ptr<int>();
    }
    const int* ids_ptr = ids.data_ptr<int>();
    if (T == 0) return;
    if (S == 0) {
        out.zero_();
        return;
    }

    moe_combine_bf16_to_bf16_kernel<<<dim3(T, (X + 511) / 512), 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(yd_pair.data_ptr<at::BFloat16>()),
        ids_ptr, sop_ptr, wts.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        T, S, X, (int)E);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
