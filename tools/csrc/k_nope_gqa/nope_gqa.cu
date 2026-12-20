// ---------------------------------------------------------------------------------------------
// SM121a pure NoPE Grouped-Query Attention kernels for Cascade-3 (HQ=32, HK=2, REP=16, D=128).
//
// Zero RoPE, zero QK norm, zero output gate, BLOCK_ROWS=64 (`anc` width 65).
//
// Parity-safe 1M Split-K Architecture (Canonical Binary Reduction Tree):
//   - Logical KV subsegment width is ALWAYS fixed at SUBSEG = 512 tokens.
//   - MAX_GLOBAL_NS = 512 physical split-K CTAs (<= 520 MiB shared scratch reused across layers):
//       * cap <= 262,144             -> subsegs_per_cta = 1 (ns <= 512)
//       * 262,144 < cap <= 524,288   -> subsegs_per_cta = 2 (ns <= 512)
//       * 524,288 < cap <= 1,048,576 -> subsegs_per_cta = 4 (ns <= 512)
//   - Each logical 512-token subsegment produces its own exact (m_s, l_s, acc_s) independently.
//   - Multi-subsegment CTAs merge logical subsegments using a fixed canonical binary merge
//     operator (merge(s0, s1), merge(s2, s3), then merge((s0, s1), (s2, s3))) via a zero-spill
//     SMEM binary carry stack.
//   - The combine kernel reduces physical CTA partials [0..ns) using the EXACT SAME canonical
//     binary merge operator and bottom-up power-of-two binary tree -> 0-bit identical outputs
//     across subsegs_per_cta in {1, 2, 4}, across ns, across M in 1..64, and across E in 1..8!
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <vector>

namespace {

constexpr int SUBSEG = 512;
constexpr int MAX_GLOBAL_NS = 512;
constexpr int COMBINE_MAX_LEVELS = 11;  // supports ns up to 1024 (levels 0..10)
constexpr float LOG2E = 1.4426950408889634f;
constexpr float NEG_INF_SENTINEL = -1e38f;

// Register-only value-passed lane tables (zero local-array stack spills, zero H2D copies).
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

template <typename T>
struct Ptr8x8 {
    Ptr8<T> r0, r1, r2, r3, r4, r5, r6, r7;
    __host__ void set(int l, int e, T* v) {
        switch (l) {
            case 0: r0.set(e, v); break; case 1: r1.set(e, v); break;
            case 2: r2.set(e, v); break; case 3: r3.set(e, v); break;
            case 4: r4.set(e, v); break; case 5: r5.set(e, v); break;
            case 6: r6.set(e, v); break; default: r7.set(e, v); break;
        }
    }
    __device__ __forceinline__ T* get(int l, int e) const {
        switch (l) {
            case 0: return r0.get(e); case 1: return r1.get(e);
            case 2: return r2.get(e); case 3: return r3.get(e);
            case 4: return r4.get(e); case 5: return r5.get(e);
            case 6: return r6.get(e); default: return r7.get(e);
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

struct I64_8 {
    int64_t v0, v1, v2, v3, v4, v5, v6, v7;
    __host__ void set(int i, int64_t v) {
        switch (i) {
            case 0: v0 = v; break; case 1: v1 = v; break;
            case 2: v2 = v; break; case 3: v3 = v; break;
            case 4: v4 = v; break; case 5: v5 = v; break;
            case 6: v6 = v; break; default: v7 = v; break;
        }
    }
    __device__ __forceinline__ int64_t get(int e) const {
        switch (e) {
            case 0: return v0; case 1: return v1;
            case 2: return v2; case 3: return v3;
            case 4: return v4; case 5: return v5;
            case 6: return v6; default: return v7;
        }
    }
};

__device__ __forceinline__ int64_t i64_min(int64_t a, int64_t b) { return a < b ? a : b; }
__device__ __forceinline__ int64_t i64_max(int64_t a, int64_t b) { return a > b ? a : b; }

// Low-level PTX helpers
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

// Exact canonical binary softmax merge operator (explicit IEEE-754 ops to prevent
// FMA contraction drift between the in-CTA merge and the combine kernel).
__device__ __forceinline__ float canonical_blend(float vA, float aA, float vB, float aB) {
    return __fadd_rn(__fmul_rn(vA, aA), __fmul_rn(vB, aB));
}

__device__ __forceinline__ void canonical_merge_meta(
    float mA, float lA,
    float mB, float lB,
    float& mOut, float& lOut,
    float& aA, float& aB,
    int& mode  // 0: take B, 1: take A, 2: blend
) {
    if (lA == 0.0f) {
        mOut = mB;
        lOut = lB;
        aA = 0.0f;
        aB = 1.0f;
        mode = 0;
    } else if (lB == 0.0f) {
        mOut = mA;
        lOut = lA;
        aA = 1.0f;
        aB = 0.0f;
        mode = 1;
    } else {
        float mn = fmaxf(mA, mB);
        aA = (mA == mn) ? 1.0f : exp2f(mA - mn);
        aB = (mB == mn) ? 1.0f : exp2f(mB - mn);
        mOut = mn;
        lOut = canonical_blend(lA, aA, lB, aB);
        mode = 2;
    }
}

// =========================================================================
// 1. Multi-lane pure NoPE KV cache scatter (`nope_gqa_prep_multi_kernel`)
// =========================================================================
// Grid: (max_M, E), block: 64 threads (1 uint4 = 8 BF16 per thread for HK=2, D=128).
__global__ void __launch_bounds__(64) nope_gqa_prep_multi_kernel(
    const __nv_bfloat16* __restrict__ QKV,
    int64_t s_qkv,
    Ptr8<__nv_bfloat16> kc_ptrs,
    Ptr8<__nv_bfloat16> vc_ptrs,
    Ptr8<const int64_t> slot_ptrs,
    Int8 m_offs,
    Int8 m_lens,
    I64_8 s_kch,
    I64_8 s_kcr,
    I64_8 s_vch,
    I64_8 s_vcr,
    int hq,
    int hk,
    int d
) {
    const int m_loc = (int)blockIdx.x;
    const int lane_id = (int)blockIdx.y;
    const int M = m_lens.get(lane_id);
    if (m_loc >= M) return;

    const int m_glob = m_offs.get(lane_id) + m_loc;
    const int64_t slot = slot_ptrs.get(lane_id)[m_loc];
    __nv_bfloat16* kc = kc_ptrs.get(lane_id);
    __nv_bfloat16* vc = vc_ptrs.get(lane_id);
    const int64_t skh = s_kch.get(lane_id);
    const int64_t skr = s_kcr.get(lane_id);
    const int64_t svh = s_vch.get(lane_id);
    const int64_t svr = s_vcr.get(lane_id);

    const int d_vec = d >> 3;  // 16 uint4 for D=128
    const int total = 2 * hk * d_vec;
    const __nv_bfloat16* qkv_row = QKV + (size_t)m_glob * s_qkv;
    const int k_base = hq * d;
    const int v_base = (hq + hk) * d;

    for (int idx = (int)threadIdx.x; idx < total; idx += (int)blockDim.x) {
        const int is_v = idx / (hk * d_vec);
        const int rem = idx - is_v * (hk * d_vec);
        const int h = rem / d_vec;
        const int v = rem - h * d_vec;
        const int c = v << 3;
        const uint4 val = *reinterpret_cast<const uint4*>(qkv_row + (is_v ? v_base : k_base) + h * d + c);
        if (is_v) {
            *reinterpret_cast<uint4*>(vc + (size_t)h * svh + (size_t)slot * svr + c) = val;
        } else {
            *reinterpret_cast<uint4*>(kc + (size_t)h * skh + (size_t)slot * skr + c) = val;
        }
    }
}

// =========================================================================
// 2. Register-clean 2-warp/CTA NoPE GQA split-K kernel (REP=16, D=128)
// =========================================================================
// 64 threads = 2 warps = 2 tokens per CTA; each warp owns 1 token x [16, 128] Q independently.
// Grid: (E * n_rg_lane, HK, ns).
// Dynamic SMEM:
//   [0 .. 16 KiB)              : smK[64][128] BF16
//   [16 KiB .. 32 KiB)         : smV[64][128] BF16
//   [32 KiB .. 32 + 16*L KiB)  : sh_acc[L][2 warps][64 floats][32 lanes] (L = log2(spc))
//   [32 + 16*L KiB .. end)     : sh_ml[L][2 warps][16 heads][2 floats (m, l)]
__global__ void __launch_bounds__(64) nope_gqa_rows_multi_kernel(
    const __nv_bfloat16* __restrict__ Q,   // [M_tot, Hq, 128] (strided s_qm, s_qh)
    Ptr8<const __nv_bfloat16> kc_ptrs,
    Ptr8<const __nv_bfloat16> vc_ptrs,
    Ptr8<const int32_t> ctl_ptrs,
    Ptr8<const int32_t> anc_ptrs,
    Int8 m_offs,
    Int8 m_lens,
    I64_8 s_kch_arr,
    I64_8 s_kcr_arr,
    I64_8 s_vch_arr,
    I64_8 s_vcr_arr,
    I64_8 s_ctl_arr,
    I64_8 s_anc_arr,
    Int8 na_arr,
    float* __restrict__ PM,                // [M_tot * Hq * ns] (null when ns == 1)
    float* __restrict__ PL,                // [M_tot * Hq * ns] (null when ns == 1)
    float* __restrict__ PACC,              // [M_tot * Hq * ns, 128] (null when ns == 1)
    __nv_bfloat16* __restrict__ OUT,       // [M_tot, Hq, 128] (strided s_om, s_oh)
    int64_t s_qm,
    int64_t s_qh,
    int64_t s_om,
    int64_t s_oh,
    int n_rg_lane,
    int Hq,
    int ns,
    int spc,
    int n_levels,
    float scale_l2
) {
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    __nv_bfloat16 (*smK)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(dyn_smem);
    __nv_bfloat16 (*smV)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(dyn_smem + 16384);
    float* sh_acc = reinterpret_cast<float*>(dyn_smem + 32768);
    float* sh_ml = sh_acc + (size_t)n_levels * (2 * 64 * 32);

    const int pid0 = (int)blockIdx.x;
    const int lane_id = pid0 / n_rg_lane;
    const int rg = pid0 - lane_id * n_rg_lane;
    const int hk = (int)blockIdx.y;
    const int s_phys = (int)blockIdx.z;

    const int m0_lane = m_offs.get(lane_id);
    const int M = m_lens.get(lane_id);
    const int r0 = rg * 2;
    if (r0 >= M) return;

    const int tid = (int)threadIdx.x;  // 0..63
    const int warp = tid >> 5;         // 0 or 1
    const int lane = tid & 31;         // 0..31
    const int group = lane >> 2;       // 0..7
    const int t4 = lane & 3;           // 0..3

    const int r_loc = r0 + warp;
    const bool q_valid = (r_loc < M);
    const int r_glob = m0_lane + (q_valid ? r_loc : r0);

    const int64_t s_kch = s_kch_arr.get(lane_id);
    const int64_t s_kcr = s_kcr_arr.get(lane_id);
    const int64_t s_vch = s_vch_arr.get(lane_id);
    const int64_t s_vcr = s_vcr_arr.get(lane_id);
    const int64_t s_ctl = s_ctl_arr.get(lane_id);
    const int64_t s_anc = s_anc_arr.get(lane_id);
    const int na = na_arr.get(lane_id);

    const __nv_bfloat16* KC = kc_ptrs.get(lane_id) + (size_t)hk * s_kch;
    const __nv_bfloat16* VC = vc_ptrs.get(lane_id) + (size_t)hk * s_vch;
    const int32_t* CTL = ctl_ptrs.get(lane_id);
    const int32_t* ANC = anc_ptrs.get(lane_id);

    const int64_t total_kv = q_valid ? (int64_t)CTL[(size_t)r_loc * s_ctl + 0] : 0LL;
    const int64_t L_w = q_valid ? (int64_t)CTL[(size_t)r_loc * s_ctl + 1] : 0LL;

    __shared__ int64_t sh_tot[2];
    __shared__ int64_t sh_L[2];
    __shared__ int64_t sh_hi[2];
    __shared__ int sh_diff;
    if (lane == 0) {
        sh_tot[warp] = q_valid ? total_kv : 0LL;
        sh_L[warp] = q_valid ? L_w : (int64_t)CTL[(size_t)r0 * s_ctl + 1];
    }
    __syncthreads();

    const int64_t max_total_kv = i64_max(sh_tot[0], sh_tot[1]);
    const int64_t L0 = sh_L[0];
    const int64_t L1 = sh_L[1];
    const bool L_same = (L0 == L1);

    const int64_t cta_start = (int64_t)s_phys * (int64_t)spc * (int64_t)SUBSEG;
    const int h0 = hk * 16 + group;
    const int h1 = h0 + 8;

    // Fast CTA-uniform exit when entire physical CTA span lies past both warps' visible KV.
    if (cta_start >= max_total_kv) {
        if (q_valid) {
            if (ns > 1) {
                const size_t sl0 = ((size_t)r_glob * Hq + h0) * ns + s_phys;
                const size_t sl1 = ((size_t)r_glob * Hq + h1) * ns + s_phys;
                if (t4 == 0) {
                    PM[sl0] = NEG_INF_SENTINEL;
                    PL[sl0] = 0.0f;
                    PM[sl1] = NEG_INF_SENTINEL;
                    PL[sl1] = 0.0f;
                }
            } else {
                __nv_bfloat16* o0 = OUT + (size_t)r_glob * s_om + (size_t)h0 * s_oh;
                __nv_bfloat16* o1 = OUT + (size_t)r_glob * s_om + (size_t)h1 * s_oh;
                const __nv_bfloat162 z = __float22bfloat162_rn(make_float2(0.0f, 0.0f));
                #pragma unroll
                for (int di = 0; di < 16; ++di) {
                    const int c = di * 8 + t4 * 2;
                    *reinterpret_cast<__nv_bfloat162*>(o0 + c) = z;
                    *reinterpret_cast<__nv_bfloat162*>(o1 + c) = z;
                }
            }
        }
        return;
    }

    // Load Q[r_glob, h0/h1, 0..127] into registers ONCE across all subsegments!
    uint32_t q_reg[8][4];
    if (q_valid) {
        const __nv_bfloat16* qp0 = Q + (size_t)r_glob * s_qm + (size_t)h0 * s_qh;
        const __nv_bfloat16* qp1 = Q + (size_t)r_glob * s_qm + (size_t)h1 * s_qh;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kk0 = ks * 16 + t4 * 2;
            const int kk1 = kk0 + 8;
            q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(qp0 + kk0);
            q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(qp1 + kk0);
            q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(qp0 + kk1);
            q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(qp1 + kk1);
        }
    }

    auto stage_kv_shared = [&](int64_t j0, int64_t max_hi_sub, bool is_v) {
        __nv_bfloat16 (*dst)[128] = is_v ? smV : smK;
        const __nv_bfloat16* src_c = is_v ? VC : KC;
        const int64_t sc_r = is_v ? s_vcr : s_kcr;
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int idx = tid + it * 64;
            const int r = idx >> 4;
            const int c = (idx & 15) << 3;
            const int cs = c ^ ((r & 7) << 3);
            const int64_t j = j0 + r;
            const bool ok = (j < max_hi_sub);
            const __nv_bfloat16* ptr = ok ? (src_c + (size_t)j * sc_r + c) : src_c;
            cp_async_16_z(&dst[r][cs], ptr, ok);
        }
        cp_async_commit();
    };

    auto stage_kv_tree = [&](int64_t j0, int r_tw, int64_t hi_tw, int64_t L_tw, bool is_v) {
        __nv_bfloat16 (*dst)[128] = is_v ? smV : smK;
        const __nv_bfloat16* src_c = is_v ? VC : KC;
        const int64_t sc_r = is_v ? s_vcr : s_kcr;
        const int32_t* anc_tw = ANC + (size_t)r_tw * s_anc;
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int idx = tid + it * 64;
            const int r = idx >> 4;
            const int c = (idx & 15) << 3;
            const int cs = c ^ ((r & 7) << 3);
            const int64_t j = j0 + r;
            const bool ok = (j < hi_tw);
            const __nv_bfloat16* ptr;
            if (!ok) {
                ptr = src_c;
            } else if (j >= L_tw) {
                const int64_t d_i = j - L_tw;
                const int64_t a = (int64_t)anc_tw[(d_i < na) ? d_i : (na - 1)];
                ptr = src_c + (size_t)a * sc_r + c;
            } else {
                ptr = src_c + (size_t)j * sc_r + c;
            }
            cp_async_16_z(&dst[r][cs], ptr, ok);
        }
        cp_async_commit();
    };

    float acc[16][4];
    float m_i0 = NEG_INF_SENTINEL, m_i1 = NEG_INF_SENTINEL;
    float l_i0 = 0.0f, l_i1 = 0.0f;

    auto compute_qk_softmax = [&](int64_t j0, int64_t sub_start, int64_t row_hi_sub,
                                  uint32_t p_reg[4][4], bool& active_tile) {
        active_tile = q_valid && (j0 < row_hi_sub) && (j0 + 64 > sub_start);
        if (!active_tile) return;

        float sc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            #pragma unroll
            for (int t = 0; t < 4; ++t) sc[ni][t] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kk0 = ks * 16;
            const int kk1 = kk0 + 8;
            const int o0 = (kk0 ^ ((group & 7) << 3)) + t4 * 2;
            const int o1 = (kk1 ^ ((group & 7) << 3)) + t4 * 2;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int kr = ni * 8 + group;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smK[kr][o0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smK[kr][o1]);
                mma_bf16_m16n8k16(sc[ni][0], sc[ni][1], sc[ni][2], sc[ni][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b1);
            }
        }

        float mt0 = NEG_INF_SENTINEL, mt1 = NEG_INF_SENTINEL;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int64_t ja = j0 + ni * 8 + t4 * 2;
            const int64_t jb = ja + 1;
            const bool oka = (ja >= sub_start && ja < row_hi_sub);
            const bool okb = (jb >= sub_start && jb < row_hi_sub);
            sc[ni][0] = oka ? (sc[ni][0] * scale_l2) : NEG_INF_SENTINEL;
            sc[ni][1] = okb ? (sc[ni][1] * scale_l2) : NEG_INF_SENTINEL;
            sc[ni][2] = oka ? (sc[ni][2] * scale_l2) : NEG_INF_SENTINEL;
            sc[ni][3] = okb ? (sc[ni][3] * scale_l2) : NEG_INF_SENTINEL;
            if (oka) {
                mt0 = fmaxf(mt0, sc[ni][0]);
                mt1 = fmaxf(mt1, sc[ni][2]);
            }
            if (okb) {
                mt0 = fmaxf(mt0, sc[ni][1]);
                mt1 = fmaxf(mt1, sc[ni][3]);
            }
        }
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

        const float mn0 = (l_i0 > 0.0f) ? fmaxf(m_i0, mt0) : mt0;
        const float mn1 = (l_i1 > 0.0f) ? fmaxf(m_i1, mt1) : mt1;
        const float a0 = (l_i0 > 0.0f) ? ((m_i0 == mn0) ? 1.0f : exp2f(m_i0 - mn0)) : 0.0f;
        const float a1 = (l_i1 > 0.0f) ? ((m_i1 == mn1) ? 1.0f : exp2f(m_i1 - mn1)) : 0.0f;

        float ls0 = 0.0f, ls1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int n0 = ks * 2, n1 = n0 + 1;
            const int64_t j0a = j0 + n0 * 8 + t4 * 2;
            const int64_t j0b = j0a + 1;
            const int64_t j1a = j0 + n1 * 8 + t4 * 2;
            const int64_t j1b = j1a + 1;
            const bool ok0a = (j0a >= sub_start && j0a < row_hi_sub);
            const bool ok0b = (j0b >= sub_start && j0b < row_hi_sub);
            const bool ok1a = (j1a >= sub_start && j1a < row_hi_sub);
            const bool ok1b = (j1b >= sub_start && j1b < row_hi_sub);
            const float p00 = ok0a ? exp2f(sc[n0][0] - mn0) : 0.0f;
            const float p01 = ok0b ? exp2f(sc[n0][1] - mn0) : 0.0f;
            const float p02 = ok0a ? exp2f(sc[n0][2] - mn1) : 0.0f;
            const float p03 = ok0b ? exp2f(sc[n0][3] - mn1) : 0.0f;
            const float p10 = ok1a ? exp2f(sc[n1][0] - mn0) : 0.0f;
            const float p11 = ok1b ? exp2f(sc[n1][1] - mn0) : 0.0f;
            const float p12 = ok1a ? exp2f(sc[n1][2] - mn1) : 0.0f;
            const float p13 = ok1b ? exp2f(sc[n1][3] - mn1) : 0.0f;
            ls0 += p00 + p01 + p10 + p11;
            ls1 += p02 + p03 + p12 + p13;
            const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(p00, p01));
            const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(p02, p03));
            const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(p10, p11));
            const __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(p12, p13));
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
            acc[di][0] *= a0;
            acc[di][1] *= a0;
            acc[di][2] *= a1;
            acc[di][3] *= a1;
        }
    };

    auto compute_pv = [&](const uint32_t p_reg[4][4]) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + t4 * 2;
            const int k1 = k0 + 8;
            const int sw0 = k0 & 7;
            const int sw1 = (k0 + 1) & 7;
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                const int c_a = ((di ^ sw0) << 3) + group;
                const int c_b = ((di ^ sw1) << 3) + group;
                const __nv_bfloat162 vb0 = __halves2bfloat162(smV[k0][c_a], smV[k0 + 1][c_b]);
                const __nv_bfloat162 vb1 = __halves2bfloat162(smV[k1][c_a], smV[k1 + 1][c_b]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vb0);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&vb1);
                mma_bf16_m16n8k16(acc[di][0], acc[di][1], acc[di][2], acc[di][3],
                                  p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b0, b1);
            }
        }
    };

    // Process each logical 512-token subsegment independently, then reduce via the
    // exact canonical binary carry tree so (spc = 1 vs 2 vs 4) is 0-bit identical!
    for (int sub = 0; sub < spc; ++sub) {
        const int64_t sub_start = cta_start + (int64_t)sub * (int64_t)SUBSEG;
        const int64_t sub_end = sub_start + (int64_t)SUBSEG;
        const int64_t row_hi_sub = q_valid ? i64_min(total_kv, sub_end) : 0LL;

        if (lane == 0) sh_hi[warp] = row_hi_sub;
        __syncthreads();
        const int64_t max_hi_sub = i64_max(sh_hi[0], sh_hi[1]);

        // Fresh softmax state for this logical 512-token subsegment (NEVER carried across subsegments!).
        #pragma unroll
        for (int di = 0; di < 16; ++di)
            #pragma unroll
            for (int t = 0; t < 4; ++t) acc[di][t] = 0.0f;
        m_i0 = NEG_INF_SENTINEL;
        m_i1 = NEG_INF_SENTINEL;
        l_i0 = 0.0f;
        l_i1 = 0.0f;

        if (sub_start < max_hi_sub) {
            for (int64_t j0 = sub_start; j0 < max_hi_sub; j0 += 64) {
                int tree_diff = 0;
                const int64_t min_L = i64_min(L0, L1);
                if (j0 + 64 > min_L) {
                    if (tid == 0) {
                        int dflag = L_same ? 0 : 1;
                        if (dflag == 0) {
                            for (int tw = 0; tw < 2; ++tw) {
                                const int rt = r0 + tw;
                                if (rt < M) {
                                    const int64_t hi_t = sh_hi[tw];
                                    const int64_t L_t = sh_L[tw];
                                    const int64_t j_end = i64_min(j0 + 64, hi_t);
                                    const int32_t* anc_t = ANC + (size_t)rt * s_anc;
                                    for (int64_t j = i64_max(j0, L_t); j < j_end; ++j) {
                                        const int64_t di = j - L_t;
                                        if ((int64_t)anc_t[(di < na) ? di : (na - 1)] != j) {
                                            dflag = 1;
                                            break;
                                        }
                                    }
                                    if (dflag) break;
                                }
                            }
                        }
                        sh_diff = dflag;
                    }
                    __syncthreads();
                    tree_diff = sh_diff;
                }

                if (tree_diff == 0) {
                    stage_kv_shared(j0, max_hi_sub, false);
                    cp_async_wait<0>();
                    __syncthreads();
                    stage_kv_shared(j0, max_hi_sub, true);

                    uint32_t p_reg[4][4];
                    bool act_t = false;
                    compute_qk_softmax(j0, sub_start, row_hi_sub, p_reg, act_t);

                    cp_async_wait<0>();
                    __syncthreads();
                    if (act_t) compute_pv(p_reg);
                    __syncthreads();
                } else {
                    for (int tw = 0; tw < 2; ++tw) {
                        const int rt = r0 + tw;
                        if (rt >= M) continue;
                        const int64_t hi_t = sh_hi[tw];
                        const int64_t L_t = sh_L[tw];
                        if (j0 >= hi_t) continue;
                        stage_kv_tree(j0, rt, hi_t, L_t, false);
                        cp_async_wait<0>();
                        __syncthreads();
                        stage_kv_tree(j0, rt, hi_t, L_t, true);

                        uint32_t p_reg[4][4];
                        bool act_t = false;
                        if (warp == tw) compute_qk_softmax(j0, sub_start, row_hi_sub, p_reg, act_t);

                        cp_async_wait<0>();
                        __syncthreads();
                        if (warp == tw && act_t) compute_pv(p_reg);
                        __syncthreads();
                    }
                }
            }
        }

        // Canonical binary carry merge across subsegments inside this CTA (only active when spc > 1).
        if (spc > 1 && q_valid) {
            int bit = sub;
            int level = 0;
            while (bit & 1) {
                const float* ml_base = sh_ml + ((size_t)level * 2 + warp) * 32;
                const float* acc_base = sh_acc + ((size_t)level * 2 + warp) * (64 * 32);
                const float mL0 = ml_base[group * 2 + 0];
                const float lL0 = ml_base[group * 2 + 1];
                const float mL1 = ml_base[(group + 8) * 2 + 0];
                const float lL1 = ml_base[(group + 8) * 2 + 1];

                float mNew0, lNew0, aL0, aR0;
                float mNew1, lNew1, aL1, aR1;
                int mode0, mode1;
                canonical_merge_meta(mL0, lL0, m_i0, l_i0, mNew0, lNew0, aL0, aR0, mode0);
                canonical_merge_meta(mL1, lL1, m_i1, l_i1, mNew1, lNew1, aL1, aR1, mode1);

                #pragma unroll
                for (int di = 0; di < 16; ++di) {
                    if (mode0 == 1) {
                        acc[di][0] = acc_base[(di * 4 + 0) * 32 + lane];
                        acc[di][1] = acc_base[(di * 4 + 1) * 32 + lane];
                    } else if (mode0 == 2) {
                        acc[di][0] = canonical_blend(acc_base[(di * 4 + 0) * 32 + lane], aL0, acc[di][0], aR0);
                        acc[di][1] = canonical_blend(acc_base[(di * 4 + 1) * 32 + lane], aL0, acc[di][1], aR0);
                    }
                    if (mode1 == 1) {
                        acc[di][2] = acc_base[(di * 4 + 2) * 32 + lane];
                        acc[di][3] = acc_base[(di * 4 + 3) * 32 + lane];
                    } else if (mode1 == 2) {
                        acc[di][2] = canonical_blend(acc_base[(di * 4 + 2) * 32 + lane], aL1, acc[di][2], aR1);
                        acc[di][3] = canonical_blend(acc_base[(di * 4 + 3) * 32 + lane], aL1, acc[di][3], aR1);
                    }
                }
                m_i0 = mNew0;
                l_i0 = lNew0;
                m_i1 = mNew1;
                l_i1 = lNew1;
                __syncwarp();
                bit >>= 1;
                level += 1;
            }
            if (sub + 1 < spc) {
                float* ml_base = sh_ml + ((size_t)level * 2 + warp) * 32;
                float* acc_base = sh_acc + ((size_t)level * 2 + warp) * (64 * 32);
                if (t4 == 0) {
                    ml_base[group * 2 + 0] = m_i0;
                    ml_base[group * 2 + 1] = l_i0;
                    ml_base[(group + 8) * 2 + 0] = m_i1;
                    ml_base[(group + 8) * 2 + 1] = l_i1;
                }
                #pragma unroll
                for (int di = 0; di < 16; ++di) {
                    acc_base[(di * 4 + 0) * 32 + lane] = acc[di][0];
                    acc_base[(di * 4 + 1) * 32 + lane] = acc[di][1];
                    acc_base[(di * 4 + 2) * 32 + lane] = acc[di][2];
                    acc_base[(di * 4 + 3) * 32 + lane] = acc[di][3];
                }
                __syncwarp();
            }
        }
    }

    if (!q_valid) return;

    if (ns == 1) {
        const float inv0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
        const float inv1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
        __nv_bfloat16* o0 = OUT + (size_t)r_glob * s_om + (size_t)h0 * s_oh;
        __nv_bfloat16* o1 = OUT + (size_t)r_glob * s_om + (size_t)h1 * s_oh;
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            const int c = di * 8 + t4 * 2;
            const __nv_bfloat162 v0 = __floats2bfloat162_rn(__fmul_rn(acc[di][0], inv0), __fmul_rn(acc[di][1], inv0));
            const __nv_bfloat162 v1 = __floats2bfloat162_rn(__fmul_rn(acc[di][2], inv1), __fmul_rn(acc[di][3], inv1));
            *reinterpret_cast<__nv_bfloat162*>(o0 + c) = v0;
            *reinterpret_cast<__nv_bfloat162*>(o1 + c) = v1;
        }
    } else {
        const size_t sl0 = ((size_t)r_glob * Hq + h0) * ns + s_phys;
        const size_t sl1 = ((size_t)r_glob * Hq + h1) * ns + s_phys;
        if (t4 == 0) {
            PM[sl0] = m_i0;
            PL[sl0] = l_i0;
            PM[sl1] = m_i1;
            PL[sl1] = l_i1;
        }
        if (l_i0 > 0.0f) {
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                const int c = di * 8 + t4 * 2;
                *reinterpret_cast<float2*>(PACC + sl0 * 128 + c) = make_float2(acc[di][0], acc[di][1]);
            }
        }
        if (l_i1 > 0.0f) {
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                const int c = di * 8 + t4 * 2;
                *reinterpret_cast<float2*>(PACC + sl1 * 128 + c) = make_float2(acc[di][2], acc[di][3]);
            }
        }
    }
}

// =========================================================================
// 3. Canonical Binary Reduction Tree Combine Kernel (`nope_gqa_combine_kernel`)
// =========================================================================
// Reduces physical CTA partials [0..ns) bottom-up using the exact same canonical
// binary carry tree as the in-CTA subsegment merge.
// Grid: (M_tot, Hq), block: 128 threads (1 thread per head_dim d in 0..127).
__global__ void __launch_bounds__(128) nope_gqa_combine_kernel(
    const float* __restrict__ PM,
    const float* __restrict__ PL,
    const float* __restrict__ PACC,
    __nv_bfloat16* __restrict__ OUT,
    int64_t s_om,
    int64_t s_oh,
    int Hq,
    int ns
) {
    const int r = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int d = (int)threadIdx.x;  // 0..127
    const size_t base = ((size_t)r * Hq + h) * ns;

    float stk_m[COMBINE_MAX_LEVELS];
    float stk_l[COMBINE_MAX_LEVELS];
    float stk_a[COMBINE_MAX_LEVELS];

    for (int s = 0; s < ns; ++s) {
        const float ls = PL[base + s];
        float cur_m = (ls > 0.0f) ? PM[base + s] : NEG_INF_SENTINEL;
        float cur_l = ls;
        float cur_a = (ls > 0.0f) ? PACC[(base + s) * 128 + d] : 0.0f;

        int bit = s;
        int lvl = 0;
        while (bit & 1) {
            float mNew, lNew, aL, aR;
            int mode;
            canonical_merge_meta(stk_m[lvl], stk_l[lvl], cur_m, cur_l, mNew, lNew, aL, aR, mode);
            if (mode == 1) {
                cur_a = stk_a[lvl];
            } else if (mode == 2) {
                cur_a = canonical_blend(stk_a[lvl], aL, cur_a, aR);
            }
            cur_m = mNew;
            cur_l = lNew;
            bit >>= 1;
            lvl += 1;
        }
        stk_m[lvl] = cur_m;
        stk_l[lvl] = cur_l;
        stk_a[lvl] = cur_a;
    }

    // Finalize all occupied levels in binary representation of `ns` (exact equivalence
    // to padding `ns` with EMPTY leaves up to the next power of 2).
    float fin_m = NEG_INF_SENTINEL;
    float fin_l = 0.0f;
    float fin_a = 0.0f;
    for (int lvl = 0; lvl < COMBINE_MAX_LEVELS; ++lvl) {
        if ((ns >> lvl) & 1) {
            float mNew, lNew, aL, aR;
            int mode;
            canonical_merge_meta(stk_m[lvl], stk_l[lvl], fin_m, fin_l, mNew, lNew, aL, aR, mode);
            if (mode == 1) {
                fin_a = stk_a[lvl];
            } else if (mode == 2) {
                fin_a = canonical_blend(stk_a[lvl], aL, fin_a, aR);
            }
            fin_m = mNew;
            fin_l = lNew;
        }
    }

    const float inv = (fin_l > 0.0f) ? (1.0f / fin_l) : 0.0f;
    OUT[(size_t)r * s_om + (size_t)h * s_oh + d] = __float2bfloat16_rn(__fmul_rn(fin_a, inv));
}

// =========================================================================
// 4. Overlap-safe multi-layer, multi-lane KV commit (`L <= 8, E <= 8`)
// =========================================================================
// Grid: (L, E), block: 64 threads.
// Processes moves sequentially j = 0..n-1 with __syncthreads() per step since DFS
// pre-order guarantees src[j] >= dst[j] (zero overwrite hazard).
__global__ void __launch_bounds__(64) nope_gqa_kv_commit_layers_multi_kernel(
    Ptr8x8<__nv_bfloat16> kc_ptrs,
    Ptr8x8<__nv_bfloat16> vc_ptrs,
    Ptr8<const int64_t> src_ptrs,
    Ptr8<const int64_t> dst_ptrs,
    Int8 n_moves,
    I64_8 s_kch_arr,
    I64_8 s_kcr_arr,
    I64_8 s_vch_arr,
    I64_8 s_vcr_arr,
    int hk,
    int d
) {
    const int l = (int)blockIdx.x;
    const int e = (int)blockIdx.y;
    const int n = n_moves.get(e);
    if (n <= 0) return;

    __nv_bfloat16* kc = kc_ptrs.get(l, e);
    __nv_bfloat16* vc = vc_ptrs.get(l, e);
    const int64_t* src = src_ptrs.get(e);
    const int64_t* dst = dst_ptrs.get(e);
    const int64_t skh = s_kch_arr.get(e);
    const int64_t skr = s_kcr_arr.get(e);
    const int64_t svh = s_vch_arr.get(e);
    const int64_t svr = s_vcr_arr.get(e);

    const int d_vec = d >> 3;
    const int per_j = 2 * hk * d_vec;
    const int tid = (int)threadIdx.x;

    for (int j = 0; j < n; ++j) {
        const int64_t s_r = src[j];
        const int64_t d_r = dst[j];
        if (s_r != d_r) {
            for (int linear = tid; linear < per_j; linear += (int)blockDim.x) {
                const int is_v = linear / (hk * d_vec);
                const int rem = linear - is_v * (hk * d_vec);
                const int h = rem / d_vec;
                const int v = rem - h * d_vec;
                const int c = v << 3;
                if (is_v) {
                    const uint4 val = *reinterpret_cast<const uint4*>(vc + (size_t)h * svh + (size_t)s_r * svr + c);
                    *reinterpret_cast<uint4*>(vc + (size_t)h * svh + (size_t)d_r * svr + c) = val;
                } else {
                    const uint4 val = *reinterpret_cast<const uint4*>(kc + (size_t)h * skh + (size_t)s_r * skr + c);
                    *reinterpret_cast<uint4*>(kc + (size_t)h * skh + (size_t)d_r * skr + c) = val;
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

// =========================================================================
// Host Launchers
// =========================================================================

void nope_gqa_prep_multi(
    torch::Tensor qkv,
    std::vector<torch::Tensor> kcs,
    std::vector<torch::Tensor> vcs,
    std::vector<torch::Tensor> slots,
    std::vector<int64_t> m_lens,
    int64_t hq,
    int64_t hk,
    int64_t d
) {
    const int E = (int)kcs.size();
    TORCH_CHECK(E >= 1 && E <= 8, "nope_gqa_prep_multi requires 1 <= E <= 8");
    TORCH_CHECK((int)vcs.size() == E && (int)slots.size() == E && (int)m_lens.size() == E, "lane list mismatch");
    TORCH_CHECK(qkv.is_cuda() && qkv.dtype() == torch::kBFloat16 && qkv.dim() == 2 && qkv.stride(1) == 1, "qkv bf16 [M_tot, qkv_dim]");
    TORCH_CHECK(d % 8 == 0 && qkv.size(1) >= (hq + 2 * hk) * d, "qkv width / alignment");
    TORCH_CHECK((qkv.stride(0) % 8 == 0) && (reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16 == 0), "qkv 16-byte align");

    const at::cuda::OptionalCUDAGuard guard(qkv.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    Ptr8<__nv_bfloat16> kc_p{}, vc_p{};
    Ptr8<const int64_t> sl_p{};
    Int8 m_offs{}, m_len_i{};
    I64_8 s_kch{}, s_kcr{}, s_vch{}, s_vcr{};

    int64_t off = 0;
    int max_M = 0;
    for (int e = 0; e < E; ++e) {
        const auto& kc = kcs[e];
        const auto& vc = vcs[e];
        const auto& sl = slots[e];
        const int Me = (int)m_lens[e];
        TORCH_CHECK(kc.dtype() == torch::kBFloat16 && vc.dtype() == torch::kBFloat16, "kv bf16");
        TORCH_CHECK(kc.dim() == 3 && vc.dim() == 3 && kc.stride(2) == 1 && vc.stride(2) == 1, "kv [Hk, cap, D]");
        TORCH_CHECK(kc.stride(0) % 8 == 0 && kc.stride(1) % 8 == 0 && vc.stride(0) % 8 == 0 && vc.stride(1) % 8 == 0, "kv 16B align");
        TORCH_CHECK(sl.dtype() == torch::kInt64 && sl.is_contiguous() && sl.numel() >= Me, "slot int64 [Me]");
        kc_p.set(e, reinterpret_cast<__nv_bfloat16*>(kc.data_ptr<at::BFloat16>()));
        vc_p.set(e, reinterpret_cast<__nv_bfloat16*>(vc.data_ptr<at::BFloat16>()));
        sl_p.set(e, sl.data_ptr<int64_t>());
        m_offs.set(e, (int32_t)off);
        m_len_i.set(e, (int32_t)Me);
        s_kch.set(e, kc.stride(0));
        s_kcr.set(e, kc.stride(1));
        s_vch.set(e, vc.stride(0));
        s_vcr.set(e, vc.stride(1));
        off += Me;
        if (Me > max_M) max_M = Me;
    }
    TORCH_CHECK(off <= qkv.size(0), "sum(m_lens) exceeds qkv rows");
    if (max_M == 0) return;

    nope_gqa_prep_multi_kernel<<<dim3(max_M, E), 64, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>()),
        qkv.stride(0),
        kc_p, vc_p, sl_p, m_offs, m_len_i,
        s_kch, s_kcr, s_vch, s_vcr,
        (int)hq, (int)hk, (int)d);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nope_gqa_rows_multi(
    torch::Tensor q,
    std::vector<torch::Tensor> kcs,
    std::vector<torch::Tensor> vcs,
    std::vector<torch::Tensor> ctls,
    std::vector<torch::Tensor> ancs,
    std::vector<int64_t> m_lens,
    torch::Tensor pm,
    torch::Tensor pl,
    torch::Tensor pacc,
    torch::Tensor out,
    int64_t ns,
    int64_t subsegs_per_cta,
    double scale
) {
    const int E = (int)kcs.size();
    TORCH_CHECK(E >= 1 && E <= 8, "nope_gqa_rows_multi requires 1 <= E <= 8");
    TORCH_CHECK((int)vcs.size() == E && (int)ctls.size() == E && (int)ancs.size() == E && (int)m_lens.size() == E,
                "lane list mismatch");
    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16 && q.dim() == 3 && q.stride(2) == 1, "q bf16 [M_tot, Hq, 128]");
    TORCH_CHECK((q.stride(0) % 2 == 0) && (q.stride(1) % 2 == 0) && (reinterpret_cast<uintptr_t>(q.data_ptr()) % 4 == 0), "q 4B align");
    TORCH_CHECK(q.size(2) == 128 && q.size(1) % 16 == 0, "NoPE GQA kernel requires D=128 and REP=16");
    TORCH_CHECK(out.dtype() == torch::kBFloat16 && out.dim() == 3 && out.stride(2) == 1, "out bf16 [M_tot, Hq, 128]");
    TORCH_CHECK((out.stride(0) % 2 == 0) && (out.stride(1) % 2 == 0) && (reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0), "out 4B align");
    TORCH_CHECK(ns >= 1 && ns <= (1 << (COMBINE_MAX_LEVELS - 1)), "ns out of range");
    TORCH_CHECK(subsegs_per_cta >= 1 && subsegs_per_cta <= 8 && (subsegs_per_cta & (subsegs_per_cta - 1)) == 0,
                "subsegs_per_cta must be a power of 2 in {1, 2, 4, 8}");

    const int Hq = (int)q.size(1);
    const int Hk = Hq / 16;

    const at::cuda::OptionalCUDAGuard guard(q.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    Ptr8<const __nv_bfloat16> kc_p{}, vc_p{};
    Ptr8<const int32_t> ctl_p{}, anc_p{};
    Int8 m_offs{}, m_len_i{}, na_arr{};
    I64_8 s_kch{}, s_kcr{}, s_vch{}, s_vcr{}, s_ctl{}, s_anc{};

    int64_t M_tot = 0;
    int max_M = 0;
    for (int e = 0; e < E; ++e) {
        const auto& kc = kcs[e];
        const auto& vc = vcs[e];
        const auto& ctl = ctls[e];
        const auto& anc = ancs[e];
        const int Me = (int)m_lens[e];
        TORCH_CHECK(kc.dtype() == torch::kBFloat16 && vc.dtype() == torch::kBFloat16, "kv bf16");
        TORCH_CHECK(kc.dim() == 3 && vc.dim() == 3 && kc.size(0) == Hk && kc.size(2) == 128, "kc [Hk, cap, 128]");
        TORCH_CHECK(vc.size(0) == Hk && vc.size(2) == 128 && kc.stride(2) == 1 && vc.stride(2) == 1, "vc [Hk, cap, 128]");
        TORCH_CHECK(kc.stride(0) % 8 == 0 && kc.stride(1) % 8 == 0 && vc.stride(0) % 8 == 0 && vc.stride(1) % 8 == 0, "kv 16B align");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(kc.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(vc.data_ptr()) % 16 == 0,
                    "kv base 16B align");
        TORCH_CHECK(ctl.dtype() == torch::kInt32 && ctl.dim() == 2 && ctl.stride(1) == 1 && ctl.size(1) >= 2 && ctl.size(0) >= Me,
                    "ctl int32 [Me, 2]");
        TORCH_CHECK(anc.dtype() == torch::kInt32 && anc.dim() == 2 && anc.stride(1) == 1 && anc.size(1) >= 1 && anc.size(0) >= Me,
                    "anc int32 [Me, na]");

        kc_p.set(e, reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr<at::BFloat16>()));
        vc_p.set(e, reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr<at::BFloat16>()));
        ctl_p.set(e, ctl.data_ptr<int32_t>());
        anc_p.set(e, anc.data_ptr<int32_t>());
        m_offs.set(e, (int32_t)M_tot);
        m_len_i.set(e, (int32_t)Me);
        s_kch.set(e, kc.stride(0));
        s_kcr.set(e, kc.stride(1));
        s_vch.set(e, vc.stride(0));
        s_vcr.set(e, vc.stride(1));
        s_ctl.set(e, ctl.stride(0));
        s_anc.set(e, anc.stride(0));
        na_arr.set(e, (int32_t)anc.size(1));
        M_tot += Me;
        if (Me > max_M) max_M = Me;
    }
    TORCH_CHECK(q.size(0) >= M_tot && out.size(0) >= M_tot && out.size(1) == Hq && out.size(2) == 128, "q/out shape");
    if (M_tot == 0 || max_M == 0) return;

    float* pm_ptr = nullptr;
    float* pl_ptr = nullptr;
    float* pacc_ptr = nullptr;
    if (ns > 1) {
        const int64_t need = M_tot * Hq * ns;
        TORCH_CHECK(pm.dtype() == torch::kFloat && pm.is_contiguous() && pm.numel() >= need, "pm [M_tot, Hq, ns]");
        TORCH_CHECK(pl.dtype() == torch::kFloat && pl.is_contiguous() && pl.numel() >= need, "pl [M_tot, Hq, ns]");
        TORCH_CHECK(pacc.dtype() == torch::kFloat && pacc.is_contiguous() && pacc.numel() >= need * 128, "pacc [M_tot, Hq, ns, 128]");
        pm_ptr = pm.data_ptr<float>();
        pl_ptr = pl.data_ptr<float>();
        pacc_ptr = pacc.data_ptr<float>();
    }

    int n_levels = 0;
    for (int v = (int)subsegs_per_cta; v > 1; v >>= 1) n_levels += 1;
    const size_t smem_bytes = 32768 + (size_t)n_levels * (2 * 64 * 32 * sizeof(float) + 2 * 16 * 2 * sizeof(float));

    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(nope_gqa_rows_multi_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr_set = true;
    }

    const int n_rg_lane = (max_M + 1) / 2;
    const float scale_l2 = (float)(scale * (double)LOG2E);
    nope_gqa_rows_multi_kernel<<<dim3(E * n_rg_lane, Hk, (int)ns), 64, smem_bytes, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        kc_p, vc_p, ctl_p, anc_p,
        m_offs, m_len_i,
        s_kch, s_kcr, s_vch, s_vcr, s_ctl, s_anc, na_arr,
        pm_ptr, pl_ptr, pacc_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        n_rg_lane, Hq, (int)ns, (int)subsegs_per_cta, n_levels, scale_l2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (ns > 1) {
        nope_gqa_combine_kernel<<<dim3((int)M_tot, Hq), 128, 0, st>>>(
            pm_ptr, pl_ptr, pacc_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            out.stride(0), out.stride(1), Hq, (int)ns);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void nope_gqa_combine(
    torch::Tensor pm,
    torch::Tensor pl,
    torch::Tensor pacc,
    torch::Tensor out,
    int64_t ns
) {
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.dim() == 3 && out.stride(2) == 1 && out.size(2) == 128,
                "out bf16 [M_tot, Hq, 128]");
    const int64_t M_tot = out.size(0);
    const int64_t Hq = out.size(1);
    TORCH_CHECK(ns >= 1 && ns <= (1 << (COMBINE_MAX_LEVELS - 1)), "ns out of range");
    const int64_t need = M_tot * Hq * ns;
    TORCH_CHECK(pm.dtype() == torch::kFloat && pm.is_contiguous() && pm.numel() >= need, "pm");
    TORCH_CHECK(pl.dtype() == torch::kFloat && pl.is_contiguous() && pl.numel() >= need, "pl");
    TORCH_CHECK(pacc.dtype() == torch::kFloat && pacc.is_contiguous() && pacc.numel() >= need * 128, "pacc");
    if (M_tot == 0) return;

    const at::cuda::OptionalCUDAGuard guard(out.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    nope_gqa_combine_kernel<<<dim3((int)M_tot, (int)Hq), 128, 0, st>>>(
        pm.data_ptr<float>(), pl.data_ptr<float>(), pacc.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        out.stride(0), out.stride(1), (int)Hq, (int)ns);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nope_gqa_kv_commit_layers_multi(
    std::vector<torch::Tensor> kcs,
    std::vector<torch::Tensor> vcs,
    std::vector<torch::Tensor> srcs,
    std::vector<torch::Tensor> dsts,
    int64_t L,
    int64_t E
) {
    TORCH_CHECK(L >= 1 && L <= 8 && E >= 1 && E <= 8, "nope_gqa_kv_commit_layers_multi requires 1 <= L, E <= 8");
    TORCH_CHECK((int64_t)kcs.size() == L * E && (int64_t)vcs.size() == L * E, "kv vector length must equal L * E");
    TORCH_CHECK((int64_t)srcs.size() == E && (int64_t)dsts.size() == E, "src/dst vector length must equal E");

    const at::cuda::OptionalCUDAGuard guard(kcs[0].device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const int hk = (int)kcs[0].size(0);
    const int d = (int)kcs[0].size(2);
    TORCH_CHECK(d % 8 == 0, "D multiple of 8");

    Ptr8x8<__nv_bfloat16> kc_p{}, vc_p{};
    Ptr8<const int64_t> src_p{}, dst_p{};
    Int8 n_moves{};
    I64_8 s_kch{}, s_kcr{}, s_vch{}, s_vcr{};

    bool any_active = false;
    for (int e = 0; e < (int)E; ++e) {
        const auto& s_t = srcs[e];
        const auto& d_t = dsts[e];
        TORCH_CHECK(s_t.dtype() == torch::kInt64 && d_t.dtype() == torch::kInt64, "src/dst int64");
        TORCH_CHECK(s_t.is_contiguous() && d_t.is_contiguous() && s_t.numel() == d_t.numel(), "src/dst match");
        const int ne = (int)s_t.numel();
        n_moves.set(e, ne);
        if (ne > 0) {
            any_active = true;
            src_p.set(e, s_t.data_ptr<int64_t>());
            dst_p.set(e, d_t.data_ptr<int64_t>());
        }
        const auto& kc0 = kcs[e];
        const auto& vc0 = vcs[e];
        s_kch.set(e, kc0.stride(0));
        s_kcr.set(e, kc0.stride(1));
        s_vch.set(e, vc0.stride(0));
        s_vcr.set(e, vc0.stride(1));
        for (int l = 0; l < (int)L; ++l) {
            const auto& kc = kcs[l * E + e];
            const auto& vc = vcs[l * E + e];
            TORCH_CHECK(kc.dtype() == torch::kBFloat16 && vc.dtype() == torch::kBFloat16, "kv bf16");
            TORCH_CHECK(kc.stride(0) == kc0.stride(0) && kc.stride(1) == kc0.stride(1) && kc.stride(2) == 1, "kc stride consistency");
            TORCH_CHECK(vc.stride(0) == vc0.stride(0) && vc.stride(1) == vc0.stride(1) && vc.stride(2) == 1, "vc stride consistency");
            TORCH_CHECK(kc.stride(0) % 8 == 0 && kc.stride(1) % 8 == 0 && vc.stride(0) % 8 == 0 && vc.stride(1) % 8 == 0, "kv 16B align");
            kc_p.set(l, e, reinterpret_cast<__nv_bfloat16*>(kc.data_ptr<at::BFloat16>()));
            vc_p.set(l, e, reinterpret_cast<__nv_bfloat16*>(vc.data_ptr<at::BFloat16>()));
        }
    }
    if (!any_active) return;

    nope_gqa_kv_commit_layers_multi_kernel<<<dim3((int)L, (int)E), 64, 0, st>>>(
        kc_p, vc_p, src_p, dst_p, n_moves,
        s_kch, s_kcr, s_vch, s_vcr, hk, d);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
