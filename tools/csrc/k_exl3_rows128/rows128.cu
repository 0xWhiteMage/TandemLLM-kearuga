// ---------------------------------------------------------------------------------------------
// Cascade-3 SM121a EXL3 decode/verify kernels (`M=1..64`, 1..4-way fused groups, BF16-safe
// predicated `v_cut`, FP32 `lm_head` path, and fused `ReLU^2` + optional tail-zero + rot_in).
//
// Bit-window extraction (`dq8` / `dq4` / `dq2x2` / `dq8_aligned` / `dq8_frac`) and `mul1`
// codebook decode follow exllamav3 (MIT License -- Copyright (c) 2025 Turboderp).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <math.h>
#include <stdint.h>

namespace cg = cooperative_groups;

#ifndef EXL3_R128_ST
#define EXL3_R128_ST 3
#endif
#ifndef EXL3_R128_PDL
#define EXL3_R128_PDL 1
#endif

namespace {

struct FragB { uint32_t r[2]; };

__device__ __forceinline__ uint32_t fshift(const uint32_t b, const uint32_t a, int shift) {
    uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
    return (uint32_t)(merged >> shift);
}
#define R128_FSHF_IMM(dst, lo, hi, imm) asm("shf.r.wrap.b32 %0, %1, %2, " #imm ";" : "=r"(dst) : "r"(lo), "r"(hi))
#define R128_BFE16_IMM(dst, src, imm) asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))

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
    R128_FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffffu;
    R128_BFE16_IMM(w6, b, 4);
    R128_BFE16_IMM(w5, b, 8);
    R128_BFE16_IMM(w4, b, 12);
    R128_BFE16_IMM(w3, b, 16);
    w2 = s & 0xffffu;
    R128_BFE16_IMM(w1, s, 4);
    R128_BFE16_IMM(w0, s, 8);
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
    w7 = b & 0xffffu;
    R128_BFE16_IMM(w6, b, 2);
    R128_BFE16_IMM(w5, b, 4);
    R128_BFE16_IMM(w4, b, 6);
    R128_BFE16_IMM(w3, b, 8);
    R128_BFE16_IMM(w2, b, 10);
    R128_BFE16_IMM(w1, b, 12);
    R128_BFE16_IMM(w0, b, 14);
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

__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                    uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* glob) {
    uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(glob));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int n> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(n) : "memory"); }

#if EXL3_R128_PDL
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" :::); }
#else
__device__ __forceinline__ void pdl_wait() {}
__device__ __forceinline__ void pdl_trigger() {}
#endif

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

// ------------------------------------------------------------------------------- input rotation
__global__ void __launch_bounds__(128) r128_rot_in_kernel(
        const __nv_bfloat16* __restrict__ X, int ldx,
        const __half* __restrict__ SUH, __half* __restrict__ XH, int M, int Kin) {
    pdl_wait();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blk = blockIdx.x * 4 + warp;
    if (blk * 128 >= Kin) {
        pdl_trigger();
        return;
    }
    const int m = blockIdx.y, g = blockIdx.z;
    const int k = blk * 128 + 4 * lane;
    const uint2 xr = *reinterpret_cast<const uint2*>(X + (size_t)m * ldx + k);
    const uint2 sr = *reinterpret_cast<const uint2*>(SUH + (size_t)g * Kin + k);
    float v0 = __uint_as_float(xr.x << 16), v1 = __uint_as_float(xr.x & 0xffff0000u);
    float v2 = __uint_as_float(xr.y << 16), v3 = __uint_as_float(xr.y & 0xffff0000u);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
    v0 *= __low2float(s01); v1 *= __high2float(s01); v2 *= __low2float(s23); v3 *= __high2float(s23);
    wht128(v0, v1, v2, v3, lane);
    __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
    __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(XH + ((size_t)g * M + m) * Kin + k) = o;
    pdl_trigger();
}

// Fused ReLU^2 + optional logical-width tail zeroing + suh + WHT128 * RSQRT128 -> fp16.
// Exact arithmetic: bf16(relu(bf16(u))^2) (zeroed for k >= eff_limit) -> * suh -> WHT128 * RSQRT128 -> fp16.
__global__ void __launch_bounds__(128) r128_relu2_rot_in_kernel(
        const __nv_bfloat16* __restrict__ U, int ldu,
        const __half* __restrict__ SUH, __half* __restrict__ XH,
        int M, int Kin, int eff_limit) {
    pdl_wait();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blk = blockIdx.x * 4 + warp;
    if (blk * 128 >= Kin) {
        pdl_trigger();
        return;
    }
    const int m = blockIdx.y, g = blockIdx.z;
    const int k = blk * 128 + 4 * lane;

    float uv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const __nv_bfloat16* up = U + (size_t)m * ldu + k;
    if (k + 4 <= eff_limit && ((reinterpret_cast<uintptr_t>(up) & 7u) == 0u)) {
        const uint2 ur = *reinterpret_cast<const uint2*>(up);
        uv[0] = __uint_as_float(ur.x << 16);
        uv[1] = __uint_as_float(ur.x & 0xffff0000u);
        uv[2] = __uint_as_float(ur.y << 16);
        uv[3] = __uint_as_float(ur.y & 0xffff0000u);
    } else if (k < eff_limit) {
        if (k + 0 < eff_limit) uv[0] = __bfloat162float(up[0]);
        if (k + 1 < eff_limit) uv[1] = __bfloat162float(up[1]);
        if (k + 2 < eff_limit) uv[2] = __bfloat162float(up[2]);
        if (k + 3 < eff_limit) uv[3] = __bfloat162float(up[3]);
    }

    float v[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        if (k + e < eff_limit) {
            const float r = (uv[e] <= 0.0f) ? 0.0f : uv[e];
            v[e] = __bfloat162float(__float2bfloat16_rn(r * r));
        } else {
            v[e] = 0.0f;
        }
    }

    const uint2 sr = *reinterpret_cast<const uint2*>(SUH + (size_t)g * Kin + k);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x);
    const __half2 s23 = *reinterpret_cast<const __half2*>(&sr.y);
    float v0 = (k + 0 < eff_limit) ? (v[0] * __low2float(s01))  : 0.0f;
    float v1 = (k + 1 < eff_limit) ? (v[1] * __high2float(s01)) : 0.0f;
    float v2 = (k + 2 < eff_limit) ? (v[2] * __low2float(s23))  : 0.0f;
    float v3 = (k + 3 < eff_limit) ? (v[3] * __high2float(s23)) : 0.0f;

    wht128(v0, v1, v2, v3, lane);
    __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
    __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(XH + ((size_t)g * M + m) * Kin + k) = o;
    pdl_trigger();
}

// ------------------------------------------------------------------------------- 4-member 64-row GEMM
template <int KB, int MT, int NTW, int WN, int WK, int ST, bool OF32, bool XSM>
__global__ void __launch_bounds__(32 * WN * WK, 1) r128_gemm_kernel(
        const __half* __restrict__ XH, const uint32_t* __restrict__ T, const __half* __restrict__ SVH,
        void* __restrict__ Yv, int ldy, int Mtot, int Kin, int ldt,
        int b1, int b2, int b3, int S, int v_cut, float mult, float softcap) {
    constexpr int TW = tile_u32(KB);
    constexpr int XR = 12;
    constexpr int XW = XSM ? 16 * MT * XR : 0;
    constexpr int SW = NTW * TW + XW;
    constexpr int RP = 132;
    extern __shared__ uint32_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wn = warp % WN, wk = warp / WN;
    const int g = lane >> 2, t = lane & 3;

    // L2-adjacent row-chunk grid: blockIdx.x = chunk * S + rank, blockIdx.y = cb.
    const int rank = blockIdx.x % S, chunk = blockIdx.x / S;
    const int cb = blockIdx.y;
    const int KT = Kin / 16;
    const int member = (cb >= b1) + (cb >= b2) + (cb >= b3);
    const int M = min(16 * MT, Mtot - chunk * 16 * MT);
    const __half* xh = XH + (size_t)member * Mtot * Kin + (size_t)chunk * 16 * MT * Kin;
    Yv = OF32 ? (void*)(reinterpret_cast<float*>(Yv) + (size_t)chunk * 16 * MT * ldy)
              : (void*)(reinterpret_cast<__nv_bfloat16*>(Yv) + (size_t)chunk * 16 * MT * ldy);

    uint32_t* stage = smem + (size_t)warp * ST * SW;
    float* red = reinterpret_cast<float*>(smem + (size_t)WN * WK * ST * SW);

    const int per_r = (KT + S - 1) / S;
    const int r0 = min(KT, rank * per_r), r1 = min(KT, r0 + per_r);
    const int per_w = (r1 - r0 + WK - 1) / WK;
    const int k0 = min(r1, r0 + wk * per_w), k1 = min(r1, k0 + per_w);
    const int nt0 = cb * 8 + wn * NTW;
    const int mrows = min(M, 16 * MT);

    if constexpr (XSM) {
        for (int e = lane; e < ST * XW; e += 32) {
            const int st_ = e / XW, w_ = e % XW;
            if (w_ / XR >= mrows) stage[st_ * SW + NTW * TW + w_] = 0u;
        }
    }
    __syncwarp();

    float acc[MT][NTW][2][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int j = 0; j < NTW; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[a][j][h][c] = 0.f;

    auto issue = [&](int kt, int buf) {
        if (kt < k1) {
            const uint4* src = reinterpret_cast<const uint4*>(T + ((size_t)kt * ldt + nt0) * TW);
            uint4* dst = reinterpret_cast<uint4*>(stage + buf * SW);
            for (int c = lane; c < NTW * TW / 4; c += 32) cp_async16(dst + c, src + c);
            if (XSM) {
                uint32_t* xs = stage + buf * SW + NTW * TW;
                for (int c = lane; c < 2 * mrows; c += 32) {
                    const int r = c >> 1, h = c & 1;
                    cp_async16(xs + r * XR + 4 * h, xh + (size_t)r * Kin + kt * 16 + 8 * h);
                }
            }
        }
        cp_commit();
    };

    uint32_t xn[MT][4];
    auto load_x = [&](int kt) {
        const int kk = kt * 16 + 2 * t;
#pragma unroll
        for (int a = 0; a < MT; ++a) {
            const int ra = 16 * a + g, rb = ra + 8;
            const uint32_t* pa = reinterpret_cast<const uint32_t*>(xh + (size_t)ra * Kin + kk);
            const uint32_t* pb = reinterpret_cast<const uint32_t*>(xh + (size_t)rb * Kin + kk);
            xn[a][0] = ra < M ? __ldg(pa) : 0u;
            xn[a][1] = rb < M ? __ldg(pb) : 0u;
            xn[a][2] = ra < M ? __ldg(pa + 4) : 0u;
            xn[a][3] = rb < M ? __ldg(pb + 4) : 0u;
        }
    };

    if (XSM) pdl_wait();
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) issue(k0 + s, s);
    if (!XSM) pdl_wait();
    if (!XSM && k0 < k1) load_x(k0);

    for (int kt = k0; kt < k1; ++kt) {
        const int i = kt - k0;
        uint32_t xa[MT][4];
        if (!XSM) {
#pragma unroll
            for (int a = 0; a < MT; ++a)
#pragma unroll
                for (int c = 0; c < 4; ++c) xa[a][c] = xn[a][c];
            if (kt + 1 < k1) load_x(kt + 1);
        }
        issue(kt + ST - 1, (i + ST - 1) % ST);
        cp_wait<ST - 1>();
        __syncwarp();
        const uint32_t* buf = stage + (i % ST) * SW;
        if (XSM) {
            const uint32_t* xs = buf + NTW * TW;
#pragma unroll
            for (int a = 0; a < MT; ++a) {
                xa[a][0] = xs[(16 * a + g) * XR + t];
                xa[a][1] = xs[(16 * a + 8 + g) * XR + t];
                xa[a][2] = xs[(16 * a + g) * XR + t + 4];
                xa[a][3] = xs[(16 * a + 8 + g) * XR + t + 4];
            }
        }
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
            FragB f0, f1;
            dq_tile<KB>(buf + j * TW, lane * 8, f0, f1);
#pragma unroll
            for (int a = 0; a < MT; ++a) {
                mma(acc[a][j][0], xa[a][0], xa[a][1], xa[a][2], xa[a][3], f0.r[0], f0.r[1]);
                mma(acc[a][j][1], xa[a][0], xa[a][1], xa[a][2], xa[a][3], f1.r[0], f1.r[1]);
            }
        }
        __syncwarp();
    }
    cp_wait<0>();
    pdl_trigger();

    for (int step = 0; step < WK; ++step) {
        if (wk == step) {
#pragma unroll
            for (int a = 0; a < MT; ++a)
#pragma unroll
                for (int j = 0; j < NTW; ++j)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = (wn * NTW + j) * 16 + h * 8 + 2 * t;
                        float* r_lo = red + (16 * a + g) * RP + col;
                        float* r_hi = red + (16 * a + 8 + g) * RP + col;
                        if (step == 0) {
                            r_lo[0] = acc[a][j][h][0]; r_lo[1] = acc[a][j][h][1];
                            r_hi[0] = acc[a][j][h][2]; r_hi[1] = acc[a][j][h][3];
                        } else {
                            r_lo[0] += acc[a][j][h][0]; r_lo[1] += acc[a][j][h][1];
                            r_hi[0] += acc[a][j][h][2]; r_hi[1] += acc[a][j][h][3];
                        }
                    }
        }
        __syncthreads();
    }

    const int nthreads = 32 * WN * WK;
    const int rows = min(M, 16 * MT);
    if (S > 1) {
        cg::cluster_group cluster = cg::this_cluster();
        cluster.sync();
        if (rank == 0) {
            for (int r = 1; r < S; ++r) {
                const float* rem = cluster.map_shared_rank(red, r);
                for (int e = threadIdx.x; e < rows * 128; e += nthreads) {
                    const int m = e >> 7, c = e & 127;
                    red[m * RP + c] += rem[m * RP + c];
                }
                __syncthreads();
            }
        }
        cluster.sync();
        if (rank != 0) return;
    }

    const int n = cb * 128 + 4 * lane;
    const uint2 sv = *reinterpret_cast<const uint2*>(SVH + n);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
    const float sv0 = __low2float(s01), sv1 = __high2float(s01);
    const float sv2 = __low2float(s23), sv3 = __high2float(s23);

    for (int m = warp; m < rows; m += WN * WK) {
        const float* rr = red + m * RP + 4 * lane;
        float v0 = rr[0], v1 = rr[1], v2 = rr[2], v3 = rr[3];
        // All 32 warp lanes participate in inverse WHT128 before any v_cut store predication.
        wht128(v0, v1, v2, v3, lane);
        v0 = v0 * RSQRT128 * sv0;
        v1 = v1 * RSQRT128 * sv1;
        v2 = v2 * RSQRT128 * sv2;
        v3 = v3 * RSQRT128 * sv3;
        if (n < v_cut) {
            if constexpr (OF32) {
                if (mult != 1.0f) { v0 *= mult; v1 *= mult; v2 *= mult; v3 *= mult; }
                if (softcap > 0.0f) {
                    v0 = softcap * ::tanhf(v0 / softcap);
                    v1 = softcap * ::tanhf(v1 / softcap);
                    v2 = softcap * ::tanhf(v2 / softcap);
                    v3 = softcap * ::tanhf(v3 / softcap);
                }
                float* yp = reinterpret_cast<float*>(Yv) + (size_t)m * ldy + n;
                if (n + 4 <= v_cut && ((reinterpret_cast<uintptr_t>(yp) & 15u) == 0u)) {
                    *reinterpret_cast<float4*>(yp) = make_float4(v0, v1, v2, v3);
                } else {
                    if (n + 0 < v_cut) yp[0] = v0;
                    if (n + 1 < v_cut) yp[1] = v1;
                    if (n + 2 < v_cut) yp[2] = v2;
                    if (n + 3 < v_cut) yp[3] = v3;
                }
            } else {
                __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(Yv) + (size_t)m * ldy + n;
                if (n + 4 <= v_cut && ((reinterpret_cast<uintptr_t>(yp) & 7u) == 0u)) {
                    __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1);
                    __nv_bfloat162 o23 = __floats2bfloat162_rn(v2, v3);
                    uint2 o;
                    o.x = *reinterpret_cast<uint32_t*>(&o01);
                    o.y = *reinterpret_cast<uint32_t*>(&o23);
                    *reinterpret_cast<uint2*>(yp) = o;
                } else {
                    if (n + 0 < v_cut) yp[0] = __float2bfloat16_rn(v0);
                    if (n + 1 < v_cut) yp[1] = __float2bfloat16_rn(v1);
                    if (n + 2 < v_cut) yp[2] = __float2bfloat16_rn(v2);
                    if (n + 3 < v_cut) yp[3] = __float2bfloat16_rn(v3);
                }
            }
        }
    }
}

template <int KB, int MT, int NTW, int WN, int WK, int ST, bool OF32, bool XSM>
void launch_r128_gemm(
        const at::Tensor& xh, const at::Tensor& t, const at::Tensor& svh, at::Tensor& y,
        int M, int Kin, int ldt, int S, int b1, int b2, int b3,
        int v_cut, float mult, float softcap, cudaStream_t stream) {
    constexpr int TW = tile_u32(KB);
    const size_t smem = (size_t)WN * WK * ST * (NTW * TW + (XSM ? 16 * MT * 12 : 0)) * 4 + (size_t)16 * MT * 132 * 4;
    auto kern = r128_gemm_kernel<KB, MT, NTW, WN, WK, ST, OF32, XSM>;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        attr = true;
    }
    cudaLaunchConfig_t cfg = {};
    const int R = (M + 16 * MT - 1) / (16 * MT);
    const int n_cb = (v_cut + 127) / 128;
    cfg.gridDim = dim3(S * R, n_cb, 1);
    cfg.blockDim = dim3(32 * WN * WK, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute at[2];
    int n_at = 0;
    if (S > 1) {
        at[n_at].id = cudaLaunchAttributeClusterDimension;
        at[n_at].val.clusterDim.x = S;
        at[n_at].val.clusterDim.y = 1;
        at[n_at].val.clusterDim.z = 1;
        n_at++;
    }
#if EXL3_R128_PDL
    at[n_at].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[n_at].val.programmaticStreamSerializationAllowed = 1;
    n_at++;
#endif
    cfg.attrs = at;
    cfg.numAttrs = n_at;
    cudaError_t e = cudaLaunchKernelEx(
        &cfg, kern,
        (const __half*)xh.data_ptr(), (const uint32_t*)t.data_ptr(), (const __half*)svh.data_ptr(),
        (void*)y.data_ptr(), (int)y.stride(0), M, Kin, ldt,
        b1, b2, b3, S, v_cut, mult, softcap);
    TORCH_CHECK(e == cudaSuccess, "exl3_r128_gemm launch: ", cudaGetErrorString(e));
}

template <typename... KArgs, typename... Args>
static void launch_pdl(void (*k)(KArgs...), dim3 grid, dim3 block, cudaStream_t st, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = 0; cfg.stream = st;
#if EXL3_R128_PDL
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
#endif
    cudaError_t e = cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...);
    TORCH_CHECK(e == cudaSuccess, "exl3_r128 aux launch: ", cudaGetErrorString(e));
}

}  // namespace

void exl3_r128_rot_in(torch::Tensor x, torch::Tensor suh, torch::Tensor xh) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0,
                "x bf16 [M, Kin] stride(0)%4==0");
    TORCH_CHECK(suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.dim() == 2, "suh fp16 [G, Kin]");
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.dim() == 3, "xh fp16 [G, M, Kin]");
    const int M = (int)x.size(0), Kin = (int)x.size(1), G = (int)suh.size(0);
    TORCH_CHECK(Kin % 128 == 0 && suh.size(1) == Kin && xh.size(0) == G && xh.size(1) == M && xh.size(2) == Kin,
                "exl3_r128_rot_in shapes");
    if (M == 0) return;
    launch_pdl(r128_rot_in_kernel, dim3((Kin / 128 + 3) / 4, M, G), dim3(128), st,
               (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0),
               (const __half*)suh.data_ptr(), (__half*)xh.data_ptr(), M, Kin);
}

void exl3_relu2_rot_in(torch::Tensor u, torch::Tensor suh, torch::Tensor xh, int64_t logical_width) {
    const at::cuda::OptionalCUDAGuard guard(u.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(u.dtype() == torch::kBFloat16 && u.dim() == 2 && u.stride(1) == 1,
                "u bf16 [M, u_cols] stride(1)==1");
    TORCH_CHECK(suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.dim() == 2, "suh fp16 [G, Kin]");
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.dim() == 3, "xh fp16 [G, M, Kin]");
    const int M = (int)u.size(0), u_cols = (int)u.size(1);
    const int G = (int)suh.size(0), Kin = (int)suh.size(1);
    TORCH_CHECK(Kin % 128 == 0 && u_cols <= Kin && xh.size(0) == G && xh.size(1) == M && xh.size(2) == Kin,
                "exl3_relu2_rot_in shapes");
    int eff_limit = (logical_width > 0 && logical_width < Kin) ? (int)logical_width : Kin;
    if (u_cols < eff_limit) eff_limit = u_cols;
    TORCH_CHECK(eff_limit >= 0 && eff_limit <= Kin, "exl3_relu2_rot_in logical_width");
    if (M == 0) return;
    launch_pdl(r128_relu2_rot_in_kernel, dim3((Kin / 128 + 3) / 4, M, G), dim3(128), st,
               (const __nv_bfloat16*)u.data_ptr(), (int)u.stride(0),
               (const __half*)suh.data_ptr(), (__half*)xh.data_ptr(), M, Kin, eff_limit);
}

#define R128_WK_CASES(KB, MT, NTW, WN, OF32, XSM)                                                      \
    switch (wk) {                                                                                      \
        case 4: launch_r128_gemm<KB, MT, NTW, WN, 4, EXL3_R128_ST, OF32, XSM>(                         \
            xh, t, svh, y, M, Kin, ldt, S, b1, b2, b3, eff_cut, (float)mult, (float)softcap, st);      \
            return;                                                                                    \
        case 8: launch_r128_gemm<KB, MT, NTW, WN, 8, EXL3_R128_ST, OF32, XSM>(                         \
            xh, t, svh, y, M, Kin, ldt, S, b1, b2, b3, eff_cut, (float)mult, (float)softcap, st);      \
            return;                                                                                    \
        default: TORCH_CHECK(false, "exl3_r128_gemm: wk must be 4 or 8, got ", wk);                    \
    }

#define R128_CFG_CASES(KB, OF32)                                                                       \
    switch (cfg) {                                                                                     \
        case 0: R128_WK_CASES(KB, 1, 8, 1, OF32, true)                                                 \
        case 1: R128_WK_CASES(KB, 1, 4, 2, OF32, false)                                                \
        case 2: R128_WK_CASES(KB, 2, 4, 2, OF32, false)                                                \
        case 3: R128_WK_CASES(KB, 2, 2, 4, OF32, false)                                                \
        case 4: R128_WK_CASES(KB, 1, 8, 1, OF32, false)                                                \
        default: TORCH_CHECK(false, "exl3_r128_gemm: bad cfg ", cfg);                                  \
    }

#define R128_KB_CASES(OF32)                                                                            \
    switch (kb) {                                                                                      \
        case 2: R128_CFG_CASES(2, OF32)                                                                \
        case 3: R128_CFG_CASES(3, OF32)                                                                \
        case 4: R128_CFG_CASES(4, OF32)                                                                \
        case 5: R128_CFG_CASES(5, OF32)                                                                \
        case 6: R128_CFG_CASES(6, OF32)                                                                \
        case 7: R128_CFG_CASES(7, OF32)                                                                \
        case 8: R128_CFG_CASES(8, OF32)                                                                \
        case 15: R128_CFG_CASES(15, OF32)                                                              \
        case 25: R128_CFG_CASES(25, OF32)                                                              \
        case 35: R128_CFG_CASES(35, OF32)                                                              \
        default: TORCH_CHECK(false, "exl3_r128_gemm: bad kb ", kb);                                    \
    }

void exl3_r128_gemm(
        torch::Tensor xh, torch::Tensor t, torch::Tensor svh, torch::Tensor y,
        int64_t kb, int64_t cfg, int64_t wk, int64_t S,
        int64_t b1, int64_t b2, int64_t b3,
        int64_t v_cut, double mult, double softcap) {
    const at::cuda::OptionalCUDAGuard guard(xh.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.dim() == 3, "xh fp16 [G, M, Kin]");
    TORCH_CHECK(t.dtype() == torch::kInt16 && t.dim() == 3 && t.stride(2) == 1 && t.stride(1) == t.size(2),
                "trellis [Kin/16, N/16, tw]");
    const int M = (int)xh.size(1), Kin = (int)xh.size(2), N = (int)t.size(1) * 16;
    const int ldt = (int)(t.stride(0) / t.stride(1));
    TORCH_CHECK(t.size(0) * 16 == Kin && N % 128 == 0 && Kin % 128 == 0, "exl3_r128_gemm shapes");
    TORCH_CHECK(svh.dtype() == torch::kHalf && svh.is_contiguous() && svh.numel() == N, "svh fp16 [N]");
    TORCH_CHECK(S >= 1 && S <= 8 && M >= 1 && M <= 128, "S in 1..8, M in 1..128");
    TORCH_CHECK(y.dim() == 2 && y.size(0) == M && y.stride(1) == 1, "y [M, out_N]");
    const int eff_cut = v_cut > 0 ? (int)v_cut : N;
    TORCH_CHECK(eff_cut >= 1 && eff_cut <= N, "v_cut must be in 1..N");
    TORCH_CHECK(y.size(1) == eff_cut, "y width must equal eff_cut");
    if (y.dtype() == torch::kFloat) {
        R128_KB_CASES(true)
    } else {
        TORCH_CHECK(y.dtype() == torch::kBFloat16, "y must be bf16 or f32");
        R128_KB_CASES(false)
    }
}
