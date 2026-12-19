// SM121a (Blackwell GB10) register-direct W4A16 NVFP4 skinny GEMM for Muse Glimmer 1.5.
//
// Dedicated compilation unit (`tools/csrc/muse_glimmer/`) supporting:
//   - `w4a16_bf16`: M in [1, 32], exact ModelOpt NVFP4 (e2m1 x e4m3 x s2) -> BF16
//   - `w4a16_f32`:  M in [1, 32], true FP32 accumulator output with optional fused
//                   `output_multiplier` and `softcap * tanhf(v / softcap)` directly in epilogue.
//
// Row invariance: both MT=1 (M <= 16) and MT=2 (17 <= M <= 32) use identical WK=16 contiguous
// K-split reduction order, guaranteeing bit-exact M=1 == M=K across all 1..32 rows.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

namespace {

template <int LDW_HINT>
__device__ __forceinline__ uint4 ld_w(const uint8_t* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (LDW_HINT == 1) {
        uint64_t pol;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    }
#else
    r = __ldg(reinterpret_cast<const uint4*>(p));
#endif
    return r;
}

__device__ __forceinline__ uint32_t ld_s(const uint8_t* p) {
    unsigned short v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_x(const void* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ void dec4(uint32_t w, uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                     uint32_t& r3) {
    asm("{\n .reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0;\n cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        " cvt.rn.f16x2.e2m1x2 %2, b2;\n cvt.rn.f16x2.e2m1x2 %3, b3;\n}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(w));
}

__device__ __forceinline__ uint32_t dec_s(uint32_t s) {
    uint32_t r;
    unsigned short h = static_cast<unsigned short>(s);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h));
    return r;
}

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t bf2h(uint32_t u) {
    float lo = __uint_as_float(u << 16), hi = __uint_as_float(u & 0xffff0000u);
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                    uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float apply_head_epilogue(float v, float mult, float softcap) {
    v *= mult;
    if (softcap > 0.0f) {
        v = softcap * tanhf(v / softcap);
    }
    return v;
}

template <int NT, int MT, int WK, int PF, int KR, int LDW_HINT, bool OUT_F32>
__global__ void __launch_bounds__(32 * WK, 1)
muse_w4a16_kernel(const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ W,
                  const uint8_t* __restrict__ S, float s2,
                  void* __restrict__ Y_void, int M, int N, int KQ,
                  int ldx, int ldw, int lds, int ldy,
                  float mult, float softcap) {
    extern __shared__ float red[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int m_base = blockIdx.x * (16 * MT);
    const int n0 = blockIdx.y * (8 * NT);
    const int per = (KQ + WK - 1) / WK;
    const int q0 = warp * per, q1 = min(KQ, q0 + per);

    const uint8_t* wrow[NT];
    const uint8_t* srow[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int r = min(n0 + 8 * i + g, N - 1);
        wrow[i] = W + (size_t)r * ldw + 16 * t;
        srow[i] = S + (size_t)r * lds + 2 * t;
    }

    const __nv_bfloat16* xrow[2 * MT];
    bool xon[2 * MT];
#pragma unroll
    for (int m = 0; m < 2 * MT; ++m) {
        int r = m_base + (m >> 1) * 16 + (m & 1) * 8 + g;
        xon[m] = r < M;
        xrow[m] = X + (size_t)(xon[m] ? r : 0) * ldx + 32 * t;
    }

    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][i][c] = 0.f;

    constexpr int NB = PF ? 2 : 1;
    uint4 wb[NB][NT];
    uint32_t sb[NB][NT];
    uint4 xb[2 * MT][4];

    auto load_x = [&](int q) {
#pragma unroll
        for (int m = 0; m < 2 * MT; ++m)
#pragma unroll
            for (int v = 0; v < 4; ++v)
                xb[m][v] = xon[m] ? ld_x(xrow[m] + (size_t)q * 128 + 8 * v)
                                  : make_uint4(0, 0, 0, 0);
    };
    auto load = [&](int buf, int q) {
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            wb[buf][i] = ld_w<LDW_HINT>(wrow[i] + (size_t)q * 64);
            sb[buf][i] = ld_s(srow[i] + (size_t)q * 8);
        }
        if (PF != 2 && !KR) load_x(q);
    };

    auto compute = [&](int buf, int q) {
        if constexpr (KR != 0) {
            uint32_t s_lo[NT], s_hi[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                uint32_t sc = dec_s(sb[buf][i]);
                s_lo[i] = __byte_perm(sc, sc, 0x1010);
                s_hi[i] = __byte_perm(sc, sc, 0x3232);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t xr[2 * MT][4];
#pragma unroll
                for (int m = 0; m < 2 * MT; ++m) {
                    const uint4 u = xon[m] ? ld_x(xrow[m] + (size_t)q * 128 + 8 * r)
                                           : make_uint4(0, 0, 0, 0);
                    xr[m][0] = bf2h(u.x); xr[m][1] = bf2h(u.y);
                    xr[m][2] = bf2h(u.z); xr[m][3] = bf2h(u.w);
                }
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    const uint32_t w = r == 0 ? wb[buf][i].x : r == 1 ? wb[buf][i].y
                                     : r == 2 ? wb[buf][i].z : wb[buf][i].w;
                    uint32_t d0, d1, d2, d3;
                    dec4(w, d0, d1, d2, d3);
                    const uint32_t s = r < 2 ? s_lo[i] : s_hi[i];
                    d0 = hmul2(d0, s); d1 = hmul2(d1, s); d2 = hmul2(d2, s); d3 = hmul2(d3, s);
#pragma unroll
                    for (int a = 0; a < MT; ++a) {
                        mma(acc[a][i], xr[2 * a][0], xr[2 * a + 1][0], xr[2 * a][1],
                            xr[2 * a + 1][1], d0, d1);
                        mma(acc[a][i], xr[2 * a][2], xr[2 * a + 1][2], xr[2 * a][3],
                            xr[2 * a + 1][3], d2, d3);
                    }
                }
            }
            return;
        }
        if constexpr (PF == 2) load_x(q);
        uint32_t xa[2 * MT][16];
#pragma unroll
        for (int m = 0; m < 2 * MT; ++m)
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                xa[m][4 * v + 0] = bf2h(xb[m][v].x);
                xa[m][4 * v + 1] = bf2h(xb[m][v].y);
                xa[m][4 * v + 2] = bf2h(xb[m][v].z);
                xa[m][4 * v + 3] = bf2h(xb[m][v].w);
            }
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            uint32_t sc = dec_s(sb[buf][i]);
            uint32_t s_lo = __byte_perm(sc, sc, 0x1010), s_hi = __byte_perm(sc, sc, 0x3232);
            uint32_t wr[4] = {wb[buf][i].x, wb[buf][i].y, wb[buf][i].z, wb[buf][i].w};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t d0, d1, d2, d3;
                dec4(wr[r], d0, d1, d2, d3);
                const uint32_t s = r < 2 ? s_lo : s_hi;
                d0 = hmul2(d0, s); d1 = hmul2(d1, s); d2 = hmul2(d2, s); d3 = hmul2(d3, s);
#pragma unroll
                for (int a = 0; a < MT; ++a) {
                    const int j0 = 2 * r, j1 = 2 * r + 1;
                    mma(acc[a][i], xa[2 * a][2 * j0], xa[2 * a + 1][2 * j0],
                        xa[2 * a][2 * j0 + 1], xa[2 * a + 1][2 * j0 + 1], d0, d1);
                    mma(acc[a][i], xa[2 * a][2 * j1], xa[2 * a + 1][2 * j1],
                        xa[2 * a][2 * j1 + 1], xa[2 * a + 1][2 * j1 + 1], d2, d3);
                }
            }
        }
    };

    if constexpr (PF != 0) {
        int q = q0;
        if (q < q1) load(0, q);
        for (; q + 1 < q1; q += 2) {
            load(1, q + 1);
            compute(0, q);
            if (q + 2 < q1) load(0, q + 2);
            compute(1, q + 1);
        }
        if (q < q1) compute(0, q);
    } else {
        for (int q = q0; q < q1; ++q) {
            load(0, q);
            compute(0, q);
        }
    }

    constexpr int R = MT * NT * 4;
    if constexpr (WK > 1) {
        if (warp > 0) {
#pragma unroll
            for (int a = 0; a < MT; ++a)
#pragma unroll
                for (int i = 0; i < NT; ++i)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        red[((warp - 1) * R + (a * NT + i) * 4 + c) * 32 + lane] = acc[a][i][c];
        }
        __syncthreads();
        if (warp > 0) return;
        for (int w = 1; w < WK; ++w)
#pragma unroll
            for (int a = 0; a < MT; ++a)
#pragma unroll
                for (int i = 0; i < NT; ++i)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        acc[a][i][c] += red[((w - 1) * R + (a * NT + i) * 4 + c) * 32 + lane];
    }

#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            const int n = n0 + 8 * i + 2 * t;
            if (n >= N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = m_base + a * 16 + h * 8 + g;
                if (m >= M) continue;
                const float v0 = acc[a][i][2 * h] * s2;
                const float v1 = acc[a][i][2 * h + 1] * s2;
                if constexpr (OUT_F32) {
                    float* y = reinterpret_cast<float*>(Y_void) + (size_t)m * ldy + n;
                    y[0] = apply_head_epilogue(v0, mult, softcap);
                    if (n + 1 < N) {
                        y[1] = apply_head_epilogue(v1, mult, softcap);
                    }
                } else {
                    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(Y_void) + (size_t)m * ldy + n;
                    const __nv_bfloat16 o0 = __float2bfloat16_rn(v0);
                    if (n + 1 < N) {
                        const __nv_bfloat16 o1 = __float2bfloat16_rn(v1);
                        __nv_bfloat162 p; p.x = o0; p.y = o1;
                        *reinterpret_cast<__nv_bfloat162*>(y) = p;
                    } else {
                        *y = o0;
                    }
                }
            }
        }
}

template <int NT, int MT, int WK, int PF, int KR, int LDW_HINT, bool OUT_F32>
void launch_muse(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& s,
                 float s2, torch::Tensor& y, float mult, float softcap) {
    const int M = (int)x.size(0), N = (int)w.size(0), K = (int)w.size(1) * 2;
    const int smem = (WK > 1) ? (WK - 1) * MT * NT * 4 * 32 * 4 : 0;
    auto kern = muse_w4a16_kernel<NT, MT, WK, PF, KR, LDW_HINT, OUT_F32>;
    static bool attr_set = false;
    if (!attr_set && smem > 48 * 1024) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr_set = true;
    }
    // Put M-tiles in blockIdx.x and N-tiles in blockIdx.y (max N/16 = 12,672 <= 65,535) so
    // sibling M-tiles for the same N-tile launch together and share W in GB10's 24 MB L2 cache.
    dim3 grid((M + 16 * MT - 1) / (16 * MT), (N + 8 * NT - 1) / (8 * NT));
    kern<<<grid, 32 * WK, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        w.data_ptr<uint8_t>(),
        s.data_ptr<uint8_t>(),
        s2,
        y.data_ptr(),
        M, N, K / 128,
        (int)x.stride(0), (int)w.stride(0), (int)s.stride(0), (int)y.stride(0),
        mult, softcap);
}

// 1-launch commit across all SWA-2048 layers + optional moved Global layers + TapSink.
// Guarantees zero overwrite hazard for Global moves because DFS pre-order satisfies src[j] >= dst[j].
__global__ void commit_muse_all_kernel(
    const int64_t* __restrict__ kr_ptrs,
    const int64_t* __restrict__ vr_ptrs,
    const int64_t* __restrict__ bk_ptrs,
    const int64_t* __restrict__ bv_ptrs,
    const int64_t* __restrict__ wpos_ptrs,
    const int64_t* __restrict__ gk_ptrs,
    const int64_t* __restrict__ gv_ptrs,
    const int64_t* __restrict__ gsh,
    int64_t tap_ring_ptr,
    int64_t tap_scratch_ptr,
    int64_t tap_pos_ptr,
    const int64_t* __restrict__ idx_arr,
    const int64_t* __restrict__ src_arr,
    const int64_t* __restrict__ dst_arr,
    int n_swa, int n_glb, int n_taps,
    int hk, int W, int bk_rows, int D, int tap_cap, int tap_H,
    int n, int moved) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int D_vec = D >> 3;  // uint4 holds 8 bf16 elements (D=128 -> 16 uint4)

    if (bid < n_swa) {
        __nv_bfloat16* kr = reinterpret_cast<__nv_bfloat16*>(kr_ptrs[bid]);
        __nv_bfloat16* vr = reinterpret_cast<__nv_bfloat16*>(vr_ptrs[bid]);
        const __nv_bfloat16* bk = reinterpret_cast<const __nv_bfloat16*>(bk_ptrs[bid]);
        const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(bv_ptrs[bid]);
        int64_t* wp = reinterpret_cast<int64_t*>(wpos_ptrs[bid]);
        const int total = n * hk * D_vec;
        for (int linear = tid; linear < total; linear += nthreads) {
            int j = linear / (hk * D_vec);
            int rem = linear - j * (hk * D_vec);
            int h = rem / D_vec;
            int v = rem - h * D_vec;
            int64_t src_r = idx_arr[j];
            int64_t dst_abs = dst_arr[j];
            int64_t dst_r = dst_abs % W;
            size_t s_off = ((size_t)h * bk_rows + src_r) * D_vec + v;
            size_t d_off = ((size_t)h * W + dst_r) * D_vec + v;
            reinterpret_cast<uint4*>(kr)[d_off] = reinterpret_cast<const uint4*>(bk)[s_off];
            reinterpret_cast<uint4*>(vr)[d_off] = reinterpret_cast<const uint4*>(bv)[s_off];
        }
        if (tid < n) {
            int64_t dst_abs = dst_arr[tid];
            wp[dst_abs % W] = dst_abs + 1;
        }
        return;
    }

    const int g_off = bid - n_swa;
    if (moved && g_off < n_glb) {
        __nv_bfloat16* gk = reinterpret_cast<__nv_bfloat16*>(gk_ptrs[g_off]);
        __nv_bfloat16* gv = reinterpret_cast<__nv_bfloat16*>(gv_ptrs[g_off]);
        const int64_t stride_h = gsh[g_off] >> 3;  // in uint4 units
        // Sequential over j=0..n-1 with __syncthreads() so src[j] >= dst[j] never clobbers unread rows.
        const int per_j = hk * D_vec;
        for (int j = 0; j < n; ++j) {
            int64_t s_r = src_arr[j];
            int64_t d_r = dst_arr[j];
            if (s_r != d_r) {
                for (int linear = tid; linear < per_j; linear += nthreads) {
                    int h = linear / D_vec;
                    int v = linear - h * D_vec;
                    size_t s_off = (size_t)h * stride_h + (size_t)s_r * D_vec + v;
                    size_t d_off = (size_t)h * stride_h + (size_t)d_r * D_vec + v;
                    reinterpret_cast<uint4*>(gk)[d_off] = reinterpret_cast<const uint4*>(gk)[s_off];
                    reinterpret_cast<uint4*>(gv)[d_off] = reinterpret_cast<const uint4*>(gv)[s_off];
                }
            }
            __syncthreads();
        }
        return;
    }

    const int t_idx = bid - n_swa - (moved ? n_glb : 0);
    if (tap_ring_ptr != 0 && t_idx >= 0 && t_idx < n_taps) {
        __nv_bfloat16* ring = reinterpret_cast<__nv_bfloat16*>(tap_ring_ptr);
        const __nv_bfloat16* sc = reinterpret_cast<const __nv_bfloat16*>(tap_scratch_ptr);
        int64_t* tpos = reinterpret_cast<int64_t*>(tap_pos_ptr);
        const int H_vec = tap_H >> 3;
        const size_t row_stride_vec = (size_t)n_taps * H_vec;
        const int total = n * H_vec;
        for (int linear = tid; linear < total; linear += nthreads) {
            int j = linear / H_vec;
            int v = linear - j * H_vec;
            int64_t src_r = idx_arr[j];
            int64_t dst_abs = dst_arr[j];
            int64_t dst_slot = dst_abs % tap_cap;
            size_t s_off = (size_t)src_r * row_stride_vec + (size_t)t_idx * H_vec + v;
            size_t d_off = (size_t)dst_slot * row_stride_vec + (size_t)t_idx * H_vec + v;
            reinterpret_cast<uint4*>(ring)[d_off] = reinterpret_cast<const uint4*>(sc)[s_off];
        }
        if (t_idx == 0 && tid < n) {
            int64_t dst_abs = dst_arr[tid];
            tpos[dst_abs % tap_cap] = dst_abs;
        }
    }
}

}  // namespace

void w4a16_bf16(torch::Tensor x, torch::Tensor w, torch::Tensor s, double s2, torch::Tensor y) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.stride(1) == 1, "x");
    TORCH_CHECK(w.scalar_type() == at::kByte && w.stride(1) == 1 && s.stride(1) == 1, "w/s");
    TORCH_CHECK(y.scalar_type() == at::kBFloat16 && y.stride(1) == 1, "y");
    TORCH_CHECK(w.size(1) % 64 == 0 && x.size(1) == w.size(1) * 2, "K");
    TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 128, "M");
    TORCH_CHECK(x.stride(0) % 8 == 0 && w.stride(0) % 16 == 0, "align");
    if (x.size(0) <= 16) {
        launch_muse<2, 1, 16, 2, 0, 0, false>(x, w, s, (float)s2, y, 1.0f, 0.0f);
    } else if (x.size(0) <= 32) {
        launch_muse<4, 2, 16, 0, 1, 1, false>(x, w, s, (float)s2, y, 1.0f, 0.0f);
    } else {
        // Keep WK=16 for bitwise M=1==M=K invariance across M=1..128; LDW_HINT=0 keeps W hot in L2 across M-tiles.
        launch_muse<4, 2, 16, 0, 1, 0, false>(x, w, s, (float)s2, y, 1.0f, 0.0f);
    }
}

void w4a16_f32(torch::Tensor x, torch::Tensor w, torch::Tensor s, double s2, torch::Tensor y,
               double mult, double softcap) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.stride(1) == 1, "x");
    TORCH_CHECK(w.scalar_type() == at::kByte && w.stride(1) == 1 && s.stride(1) == 1, "w/s");
    TORCH_CHECK(y.scalar_type() == at::kFloat && y.stride(1) == 1, "y");
    TORCH_CHECK(w.size(1) % 64 == 0 && x.size(1) == w.size(1) * 2, "K");
    TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 128, "M");
    TORCH_CHECK(x.stride(0) % 8 == 0 && w.stride(0) % 16 == 0, "align");
    if (x.size(0) <= 16) {
        launch_muse<2, 1, 16, 2, 0, 0, true>(x, w, s, (float)s2, y, (float)mult, (float)softcap);
    } else if (x.size(0) <= 32) {
        launch_muse<4, 2, 16, 0, 1, 1, true>(x, w, s, (float)s2, y, (float)mult, (float)softcap);
    } else {
        launch_muse<4, 2, 16, 0, 1, 0, true>(x, w, s, (float)s2, y, (float)mult, (float)softcap);
    }
}

void commit_muse_all(
    torch::Tensor kr_ptrs, torch::Tensor vr_ptrs,
    torch::Tensor bk_ptrs, torch::Tensor bv_ptrs,
    torch::Tensor wpos_ptrs,
    torch::Tensor gk_ptrs, torch::Tensor gv_ptrs, torch::Tensor gsh,
    int64_t tap_ring_ptr, int64_t tap_scratch_ptr, int64_t tap_pos_ptr,
    torch::Tensor idx_arr, torch::Tensor src_arr, torch::Tensor dst_arr,
    int64_t hk, int64_t W, int64_t bk_rows, int64_t D,
    int64_t n_taps, int64_t tap_cap, int64_t tap_H, int64_t moved) {
    const int n = (int)idx_arr.numel();
    if (n <= 0) return;
    const int n_swa = (int)kr_ptrs.numel();
    const int n_glb = (int)gk_ptrs.numel();
    const int mflag = moved ? 1 : 0;
    const int nt = tap_ring_ptr != 0 ? (int)n_taps : 0;
    const int blocks = n_swa + (mflag ? n_glb : 0) + nt;
    if (blocks <= 0) return;
    commit_muse_all_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        kr_ptrs.data_ptr<int64_t>(), vr_ptrs.data_ptr<int64_t>(),
        bk_ptrs.data_ptr<int64_t>(), bv_ptrs.data_ptr<int64_t>(),
        wpos_ptrs.data_ptr<int64_t>(),
        n_glb > 0 ? gk_ptrs.data_ptr<int64_t>() : nullptr,
        n_glb > 0 ? gv_ptrs.data_ptr<int64_t>() : nullptr,
        n_glb > 0 ? gsh.data_ptr<int64_t>() : nullptr,
        tap_ring_ptr, tap_scratch_ptr, tap_pos_ptr,
        idx_arr.data_ptr<int64_t>(), src_arr.data_ptr<int64_t>(), dst_arr.data_ptr<int64_t>(),
        n_swa, n_glb, nt,
        (int)hk, (int)W, (int)bk_rows, (int)D, (int)tap_cap, (int)tap_H,
        n, mflag);
}
