// ---------------------------------------------------------------------------------------------
// Cascade-3 SM121a Fused FP32 Router GEMV + Deterministic Top-k Renorm Kernels
//   Stage 1 (`cascade3_router_gemv_cuda`):
//     Grid (E, ceil(M / RM)), Block 128 (4 warps), RM in {1, 2, 4, 8}.
//     Loads each FP32 gate weight float4 ONCE and reuses across active RM rows, promoting BF16
//     inputs to FP32 with explicitly ordered fmaf and an identical 4-warp reduction tree across
//     every RM -> strictly bitwise row-invariant (M=1 == M=k). Optional fused FP32 sigmoid.
//   Stage 2 (`cascade3_router_topk_renorm_cuda`):
//     Grid M, Block 32 (1 warp per row). Register-resident for E <= 512 (4 elems/lane for E=128)
//     plus general-E fallback. Exact lower-index tie-break `(a.sel > b.sel) || (a.sel == b.sel && a.id < b.id)`,
//     alive-bitmask winner exclusion (safe even under -inf ties), ordered FP32 sum 0..k-1 + eps,
//     exact __fdiv_rn / __fmul_rn renorm * scale. Strictly bitwise M=1 == M=k invariant.
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace cascade3_rtr {

__device__ __forceinline__ float rtr_b2f(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ float rtr_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

union RtrBf16x4 {
    uint2 u2;
    __nv_bfloat16 b[4];
};

template <int RM, bool X_F32, bool APPLY_SIGMOID, bool VEC4>
__global__ void __launch_bounds__(128) cascade3_router_gemv_kernel(
    const void* __restrict__ X_VOID,
    const float* __restrict__ W,
    float* __restrict__ OUT,
    int64_t ld_x,
    int M,
    int E,
    int K
) {
    const int e = (int)blockIdx.x;
    const int m0 = (int)blockIdx.y * RM;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float acc[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) acc[r] = 0.0f;

    const float* w_row = W + (int64_t)e * K;

    if constexpr (VEC4) {
        const int n_vecs = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        for (int v = tid; v < n_vecs; v += 128) {
            const float4 wv = w4[v];
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                const int m = m0 + r;
                if (m < M) {
                    if constexpr (X_F32) {
                        const float* xr = reinterpret_cast<const float*>(X_VOID) + (int64_t)m * ld_x;
                        const float4 xv = reinterpret_cast<const float4*>(xr)[v];
                        acc[r] = fmaf(xv.x, wv.x, acc[r]);
                        acc[r] = fmaf(xv.y, wv.y, acc[r]);
                        acc[r] = fmaf(xv.z, wv.z, acc[r]);
                        acc[r] = fmaf(xv.w, wv.w, acc[r]);
                    } else {
                        const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(X_VOID) + (int64_t)m * ld_x;
                        RtrBf16x4 xv;
                        xv.u2 = reinterpret_cast<const uint2*>(xr)[v];
                        acc[r] = fmaf(rtr_b2f(xv.b[0]), wv.x, acc[r]);
                        acc[r] = fmaf(rtr_b2f(xv.b[1]), wv.y, acc[r]);
                        acc[r] = fmaf(rtr_b2f(xv.b[2]), wv.z, acc[r]);
                        acc[r] = fmaf(rtr_b2f(xv.b[3]), wv.w, acc[r]);
                    }
                }
            }
        }
    } else {
        for (int k = tid; k < K; k += 128) {
            const float wv = w_row[k];
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                const int m = m0 + r;
                if (m < M) {
                    float xv;
                    if constexpr (X_F32) {
                        xv = reinterpret_cast<const float*>(X_VOID)[(int64_t)m * ld_x + k];
                    } else {
                        xv = rtr_b2f(reinterpret_cast<const __nv_bfloat16*>(X_VOID)[(int64_t)m * ld_x + k]);
                    }
                    acc[r] = fmaf(xv, wv, acc[r]);
                }
            }
        }
    }

    __shared__ float sh[RM][4];
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        float s = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, off));
        }
        if (lane == 0) sh[r][warp] = s;
    }
    __syncthreads();

    if (tid < RM) {
        const int m = m0 + tid;
        if (m < M) {
            float tot = sh[tid][0];
            tot = __fadd_rn(tot, sh[tid][1]);
            tot = __fadd_rn(tot, sh[tid][2]);
            tot = __fadd_rn(tot, sh[tid][3]);
            OUT[(int64_t)m * E + e] = APPLY_SIGMOID ? rtr_sigmoid(tot) : tot;
        }
    }
}

template <int RM, bool X_F32, bool APPLY_SIGMOID>
void dispatch_gemv_vec(
    const void* x_p, const float* w_p, float* o_p,
    int64_t ld_x, int M, int E, int K, bool vec4, cudaStream_t st
) {
    dim3 grid(E, (M + RM - 1) / RM);
    if (vec4) {
        cascade3_router_gemv_kernel<RM, X_F32, APPLY_SIGMOID, true><<<grid, dim3(128), 0, st>>>(
            x_p, w_p, o_p, ld_x, M, E, K
        );
    } else {
        cascade3_router_gemv_kernel<RM, X_F32, APPLY_SIGMOID, false><<<grid, dim3(128), 0, st>>>(
            x_p, w_p, o_p, ld_x, M, E, K
        );
    }
}

template <bool X_F32, bool APPLY_SIGMOID>
void dispatch_gemv_rm(
    const void* x_p, const float* w_p, float* o_p,
    int64_t ld_x, int M, int E, int K, bool vec4, cudaStream_t st
) {
    if (M == 1) {
        dispatch_gemv_vec<1, X_F32, APPLY_SIGMOID>(x_p, w_p, o_p, ld_x, M, E, K, vec4, st);
    } else if (M == 2) {
        dispatch_gemv_vec<2, X_F32, APPLY_SIGMOID>(x_p, w_p, o_p, ld_x, M, E, K, vec4, st);
    } else if (M <= 4) {
        dispatch_gemv_vec<4, X_F32, APPLY_SIGMOID>(x_p, w_p, o_p, ld_x, M, E, K, vec4, st);
    } else {
        dispatch_gemv_vec<8, X_F32, APPLY_SIGMOID>(x_p, w_p, o_p, ld_x, M, E, K, vec4, st);
    }
}

template <int MAX_CHUNKS, bool APPLY_SIGMOID>
__global__ void __launch_bounds__(32) cascade3_router_topk_reg_kernel(
    const float* __restrict__ SCORES_IN,
    const float* __restrict__ BIAS,
    int32_t* __restrict__ OUT_IDS,
    float* __restrict__ OUT_WTS,
    int64_t ld_in,
    int M,
    int E,
    int k,
    float scale,
    float eps
) {
    const int m = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    if (m >= M) return;

    const float* row = SCORES_IN + (int64_t)m * ld_in;
    float sc[MAX_CHUNKS];
    float sl[MAX_CHUNKS];
    uint32_t alive = 0u;

#pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        const int e = lane + c * 32;
        if (e < E) {
            const float v = row[e];
            const float s = APPLY_SIGMOID ? rtr_sigmoid(v) : v;
            sc[c] = s;
            sl[c] = __fadd_rn(s, BIAS[e]);
            alive |= (1u << c);
        } else {
            sc[c] = 0.0f;
            sl[c] = -INFINITY;
        }
    }

    int sel_ids[32];
    float sel_scs[32];

    for (int j = 0; j < k; ++j) {
        float best_sel = -INFINITY;
        float best_sc = 0.0f;
        int best_id = 0x7fffffff;

#pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            if ((alive >> c) & 1u) {
                const int e = lane + c * 32;
                const float v = sl[c];
                if (best_id == 0x7fffffff || v > best_sel || (v == best_sel && e < best_id)) {
                    best_sel = v;
                    best_sc = sc[c];
                    best_id = e;
                }
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o_sel = __shfl_xor_sync(0xffffffffu, best_sel, off);
            const float o_sc  = __shfl_xor_sync(0xffffffffu, best_sc, off);
            const int   o_id  = __shfl_xor_sync(0xffffffffu, best_id, off);
            if (o_id != 0x7fffffff &&
                (best_id == 0x7fffffff || o_sel > best_sel || (o_sel == best_sel && o_id < best_id))) {
                best_sel = o_sel;
                best_sc = o_sc;
                best_id = o_id;
            }
        }

#pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            if (lane + c * 32 == best_id) {
                alive &= ~(1u << c);
            }
        }
        if (lane == 0) {
            sel_ids[j] = best_id;
            sel_scs[j] = best_sc;
        }
    }

    if (lane == 0) {
        float sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            sum = __fadd_rn(sum, sel_scs[j]);
        }
        const float denom = __fadd_rn(sum, eps);
        int32_t* id_out = OUT_IDS + (int64_t)m * k;
        float* wt_out = OUT_WTS + (int64_t)m * k;
        for (int j = 0; j < k; ++j) {
            id_out[j] = sel_ids[j];
            wt_out[j] = __fmul_rn(__fdiv_rn(sel_scs[j], denom), scale);
        }
    }
}

template <bool APPLY_SIGMOID>
__global__ void __launch_bounds__(32) cascade3_router_topk_general_kernel(
    const float* __restrict__ SCORES_IN,
    const float* __restrict__ BIAS,
    int32_t* __restrict__ OUT_IDS,
    float* __restrict__ OUT_WTS,
    int64_t ld_in,
    int M,
    int E,
    int k,
    float scale,
    float eps
) {
    const int m = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    if (m >= M) return;

    const float* row = SCORES_IN + (int64_t)m * ld_in;
    int sel_ids[32];
    float sel_scs[32];

    for (int j = 0; j < k; ++j) {
        float best_sel = -INFINITY;
        float best_sc = 0.0f;
        int best_id = 0x7fffffff;

        for (int e = lane; e < E; e += 32) {
            bool used = false;
            for (int p = 0; p < j; ++p) {
                if (sel_ids[p] == e) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            const float v = row[e];
            const float s = APPLY_SIGMOID ? rtr_sigmoid(v) : v;
            const float sl = __fadd_rn(s, BIAS[e]);
            if (best_id == 0x7fffffff || sl > best_sel || (sl == best_sel && e < best_id)) {
                best_sel = sl;
                best_sc = s;
                best_id = e;
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o_sel = __shfl_xor_sync(0xffffffffu, best_sel, off);
            const float o_sc  = __shfl_xor_sync(0xffffffffu, best_sc, off);
            const int   o_id  = __shfl_xor_sync(0xffffffffu, best_id, off);
            if (o_id != 0x7fffffff &&
                (best_id == 0x7fffffff || o_sel > best_sel || (o_sel == best_sel && o_id < best_id))) {
                best_sel = o_sel;
                best_sc = o_sc;
                best_id = o_id;
            }
        }

        // Broadcast winner to all lanes so `sel_ids[0..j]` is uniform across the warp.
        const int win_id = __shfl_sync(0xffffffffu, best_id, 0);
        const float win_sc = __shfl_sync(0xffffffffu, best_sc, 0);
        sel_ids[j] = win_id;
        sel_scs[j] = win_sc;
    }

    if (lane == 0) {
        float sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            sum = __fadd_rn(sum, sel_scs[j]);
        }
        const float denom = __fadd_rn(sum, eps);
        int32_t* id_out = OUT_IDS + (int64_t)m * k;
        float* wt_out = OUT_WTS + (int64_t)m * k;
        for (int j = 0; j < k; ++j) {
            id_out[j] = sel_ids[j];
            wt_out[j] = __fmul_rn(__fdiv_rn(sel_scs[j], denom), scale);
        }
    }
}

template <bool APPLY_SIGMOID>
void launch_topk(
    const float* in_p, const float* b_p, int32_t* id_p, float* wt_p,
    int64_t ld_in, int M, int E, int k, float scale, float eps, cudaStream_t st
) {
    if (E <= 128) {
        cascade3_router_topk_reg_kernel<4, APPLY_SIGMOID><<<dim3(M), dim3(32), 0, st>>>(
            in_p, b_p, id_p, wt_p, ld_in, M, E, k, scale, eps
        );
    } else if (E <= 256) {
        cascade3_router_topk_reg_kernel<8, APPLY_SIGMOID><<<dim3(M), dim3(32), 0, st>>>(
            in_p, b_p, id_p, wt_p, ld_in, M, E, k, scale, eps
        );
    } else if (E <= 512) {
        cascade3_router_topk_reg_kernel<16, APPLY_SIGMOID><<<dim3(M), dim3(32), 0, st>>>(
            in_p, b_p, id_p, wt_p, ld_in, M, E, k, scale, eps
        );
    } else {
        cascade3_router_topk_general_kernel<APPLY_SIGMOID><<<dim3(M), dim3(32), 0, st>>>(
            in_p, b_p, id_p, wt_p, ld_in, M, E, k, scale, eps
        );
    }
}

}  // namespace cascade3_rtr

void cascade3_router_gemv_cuda(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor out,
    bool apply_sigmoid
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1 &&
                (x.dtype() == torch::kBFloat16 || x.dtype() == torch::kFloat32),
                "x must be CUDA bf16/fp32 [M, K] with unit inner stride");
    TORCH_CHECK(w.is_cuda() && w.dtype() == torch::kFloat32 && w.is_contiguous() && w.dim() == 2,
                "w must be contiguous CUDA fp32 [E, K]");
    const int M = (int)x.size(0);
    const int K = (int)x.size(1);
    const int E = (int)w.size(0);
    TORCH_CHECK((int)w.size(1) == K, "w K mismatch");
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat32 && out.is_contiguous() &&
                out.dim() == 2 && out.size(0) == M && out.size(1) == E,
                "out must be contiguous CUDA fp32 [M, E]");
    if (M == 0 || E == 0) return;

    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const void* x_p = x.data_ptr();
    const float* w_p = w.data_ptr<float>();
    float* o_p = out.data_ptr<float>();
    const int64_t ld_x = x.stride(0);
    const bool x_f32 = (x.dtype() == torch::kFloat32);
    const uintptr_t x_align = x_f32 ? 15u : 7u;
    const bool vec4 = ((K & 3) == 0) && ((ld_x & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(w_p) & 15u) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x_p) & x_align) == 0);

    if (x_f32) {
        if (apply_sigmoid) {
            cascade3_rtr::dispatch_gemv_rm<true, true>(x_p, w_p, o_p, ld_x, M, E, K, vec4, st);
        } else {
            cascade3_rtr::dispatch_gemv_rm<true, false>(x_p, w_p, o_p, ld_x, M, E, K, vec4, st);
        }
    } else {
        if (apply_sigmoid) {
            cascade3_rtr::dispatch_gemv_rm<false, true>(x_p, w_p, o_p, ld_x, M, E, K, vec4, st);
        } else {
            cascade3_rtr::dispatch_gemv_rm<false, false>(x_p, w_p, o_p, ld_x, M, E, K, vec4, st);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cascade3_router_topk_renorm_cuda(
    torch::Tensor scores_or_logits,
    torch::Tensor bias,
    torch::Tensor out_ids,
    torch::Tensor out_wts,
    int64_t k,
    double scale,
    double eps,
    bool apply_sigmoid
) {
    TORCH_CHECK(scores_or_logits.is_cuda() && scores_or_logits.dtype() == torch::kFloat32 &&
                scores_or_logits.dim() == 2 && scores_or_logits.stride(1) == 1,
                "scores_or_logits must be CUDA fp32 [M, E] with unit inner stride");
    const int M = (int)scores_or_logits.size(0);
    const int E = (int)scores_or_logits.size(1);
    TORCH_CHECK(k >= 1 && k <= 32 && k <= E, "k must satisfy 1 <= k <= min(32, E)");
    TORCH_CHECK(bias.is_cuda() && bias.dtype() == torch::kFloat32 && bias.is_contiguous() && bias.numel() == E,
                "bias must be contiguous CUDA fp32 [E]");
    TORCH_CHECK(out_ids.is_cuda() && out_ids.dtype() == torch::kInt32 && out_ids.is_contiguous() &&
                out_ids.dim() == 2 && out_ids.size(0) == M && out_ids.size(1) == k,
                "out_ids must be contiguous CUDA int32 [M, k]");
    TORCH_CHECK(out_wts.is_cuda() && out_wts.dtype() == torch::kFloat32 && out_wts.is_contiguous() &&
                out_wts.dim() == 2 && out_wts.size(0) == M && out_wts.size(1) == k,
                "out_wts must be contiguous CUDA fp32 [M, k]");
    if (M == 0) return;

    const at::cuda::OptionalCUDAGuard guard(scores_or_logits.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const float* in_p = scores_or_logits.data_ptr<float>();
    const float* b_p = bias.data_ptr<float>();
    int32_t* id_p = out_ids.data_ptr<int32_t>();
    float* wt_p = out_wts.data_ptr<float>();
    const int64_t ld_in = scores_or_logits.stride(0);

    if (apply_sigmoid) {
        cascade3_rtr::launch_topk<true>(in_p, b_p, id_p, wt_p, ld_in, M, E, (int)k, (float)scale, (float)eps, st);
    } else {
        cascade3_rtr::launch_topk<false>(in_p, b_p, id_p, wt_p, ld_in, M, E, (int)k, (float)scale, (float)eps, st);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
