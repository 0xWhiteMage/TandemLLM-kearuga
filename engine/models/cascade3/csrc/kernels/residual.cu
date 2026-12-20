// ---------------------------------------------------------------------------------------------
// Cascade-3 SM121a Fused Deterministic Residual + RMSNorm Kernels
//   Modes:
//     RES_RMS_ONLY (0): out_norm = rmsnorm(h, w, eps)                 [h untouched]
//     RES_ADD_RMS  (1): h_next = BF16(h + d); out_h = h_next;         out_norm = rmsnorm(h_next, w, eps)
//     RES_ADD2_RMS (2): moe_sum = BF16(d1 + d2); h_next = BF16(h + moe_sum);
//                       out_h = h_next;                               out_norm = rmsnorm(h_next, w, eps)
//
// Strict Determinism & Row Invariance:
//   - 1 CTA (256 threads = 8 warps) per row -> zero M-dependent reduction geometry.
//   - Fixed per-thread sequential FP32 sum-of-squares, fixed warp shuffle (16,8,4,2,1),
//     ordered warp-0 sum (0..7) -> rsqrtf(__fadd_rn(__fdiv_rn(tot, H), eps)).
//   - Exact two-rounding BF16 semantics on RES_ADD2_RMS (never folds the two additions).
//   - Register-resident single-read uint4 (8x BF16) path for H <= 4096, H % 8 == 0 (Cascade-3 H=2688).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace cascade3_res {

enum ResMode : int {
    RES_RMS_ONLY = 0,
    RES_ADD_RMS  = 1,
    RES_ADD2_RMS = 2,
};

__device__ __forceinline__ float res_b2f(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 res_f2b(float x) {
    return __float2bfloat16_rn(x);
}

union ResVec8 {
    uint4 u4;
    __nv_bfloat16 b[8];
};

__device__ __forceinline__ float res_block_reduce_inv_rms(float sq, int H, float eps) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, off));
    }

    __shared__ float sh_warp[8];
    if (lane == 0) sh_warp[warp] = sq;
    __syncthreads();

    __shared__ float sh_inv;
    if (tid == 0) {
        float tot = sh_warp[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            tot = __fadd_rn(tot, sh_warp[w]);
        }
        sh_inv = rsqrtf(__fadd_rn(__fdiv_rn(tot, (float)H), eps));
    }
    __syncthreads();
    return sh_inv;
}

template <int MODE, bool W_F32>
__global__ void __launch_bounds__(256) cascade3_residual_vec8_reg_kernel(
    const __nv_bfloat16* __restrict__ H_IN,
    const __nv_bfloat16* __restrict__ D1_IN,
    const __nv_bfloat16* __restrict__ D2_IN,
    const void* __restrict__ W_VOID,
    __nv_bfloat16* __restrict__ H_OUT,
    __nv_bfloat16* __restrict__ N_OUT,
    int64_t ld_h,
    int64_t ld_d1,
    int64_t ld_d2,
    int64_t ld_oh,
    int64_t ld_on,
    int H,
    float eps
) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int n_vecs = H >> 3;

    const uint4* h_row = reinterpret_cast<const uint4*>(H_IN + (int64_t)m * ld_h);
    const uint4* d1_row = (MODE >= RES_ADD_RMS) ? reinterpret_cast<const uint4*>(D1_IN + (int64_t)m * ld_d1) : nullptr;
    const uint4* d2_row = (MODE == RES_ADD2_RMS) ? reinterpret_cast<const uint4*>(D2_IN + (int64_t)m * ld_d2) : nullptr;
    uint4* oh_row = (MODE >= RES_ADD_RMS) ? reinterpret_cast<uint4*>(H_OUT + (int64_t)m * ld_oh) : nullptr;
    uint4* on_row = reinterpret_cast<uint4*>(N_OUT + (int64_t)m * ld_on);

    // H <= 4096 => n_vecs <= 512 => at most 2 uint4 vectors (16 elems) per thread.
    float vals[2][8];
    float sq = 0.0f;

#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int v = tid + it * 256;
        if (v < n_vecs) {
            ResVec8 hv;
            hv.u4 = h_row[v];
            ResVec8 d1v, d2v, outv;
            if constexpr (MODE >= RES_ADD_RMS) {
                d1v.u4 = d1_row[v];
            }
            if constexpr (MODE == RES_ADD2_RMS) {
                d2v.u4 = d2_row[v];
            }

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float hn;
                if constexpr (MODE == RES_RMS_ONLY) {
                    hn = res_b2f(hv.b[j]);
                } else if constexpr (MODE == RES_ADD_RMS) {
                    const __nv_bfloat16 s = res_f2b(__fadd_rn(res_b2f(hv.b[j]), res_b2f(d1v.b[j])));
                    outv.b[j] = s;
                    hn = res_b2f(s);
                } else {
                    const __nv_bfloat16 moe_s = res_f2b(__fadd_rn(res_b2f(d1v.b[j]), res_b2f(d2v.b[j])));
                    const __nv_bfloat16 s = res_f2b(__fadd_rn(res_b2f(hv.b[j]), res_b2f(moe_s)));
                    outv.b[j] = s;
                    hn = res_b2f(s);
                }
                vals[it][j] = hn;
                sq = __fadd_rn(sq, __fmul_rn(hn, hn));
            }
            if constexpr (MODE >= RES_ADD_RMS) {
                oh_row[v] = outv.u4;
            }
        }
    }

    const float inv = res_block_reduce_inv_rms(sq, H, eps);

#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int v = tid + it * 256;
        if (v < n_vecs) {
            ResVec8 nv;
            if constexpr (W_F32) {
                const float4* w4 = reinterpret_cast<const float4*>(W_VOID);
                const float4 w0 = w4[v * 2 + 0];
                const float4 w1 = w4[v * 2 + 1];
                nv.b[0] = res_f2b(__fmul_rn(w0.x, __fmul_rn(vals[it][0], inv)));
                nv.b[1] = res_f2b(__fmul_rn(w0.y, __fmul_rn(vals[it][1], inv)));
                nv.b[2] = res_f2b(__fmul_rn(w0.z, __fmul_rn(vals[it][2], inv)));
                nv.b[3] = res_f2b(__fmul_rn(w0.w, __fmul_rn(vals[it][3], inv)));
                nv.b[4] = res_f2b(__fmul_rn(w1.x, __fmul_rn(vals[it][4], inv)));
                nv.b[5] = res_f2b(__fmul_rn(w1.y, __fmul_rn(vals[it][5], inv)));
                nv.b[6] = res_f2b(__fmul_rn(w1.z, __fmul_rn(vals[it][6], inv)));
                nv.b[7] = res_f2b(__fmul_rn(w1.w, __fmul_rn(vals[it][7], inv)));
            } else {
                ResVec8 wv;
                wv.u4 = reinterpret_cast<const uint4*>(W_VOID)[v];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    nv.b[j] = res_f2b(__fmul_rn(res_b2f(wv.b[j]), __fmul_rn(vals[it][j], inv)));
                }
            }
            on_row[v] = nv.u4;
        }
    }
}

template <int MODE, bool W_F32>
__global__ void __launch_bounds__(256) cascade3_residual_scalar_kernel(
    const __nv_bfloat16* __restrict__ H_IN,
    const __nv_bfloat16* __restrict__ D1_IN,
    const __nv_bfloat16* __restrict__ D2_IN,
    const void* __restrict__ W_VOID,
    __nv_bfloat16* __restrict__ H_OUT,
    __nv_bfloat16* __restrict__ N_OUT,
    int64_t ld_h,
    int64_t ld_d1,
    int64_t ld_d2,
    int64_t ld_oh,
    int64_t ld_on,
    int H,
    float eps
) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;

    const __nv_bfloat16* h_row = H_IN + (int64_t)m * ld_h;
    const __nv_bfloat16* d1_row = (MODE >= RES_ADD_RMS) ? (D1_IN + (int64_t)m * ld_d1) : nullptr;
    const __nv_bfloat16* d2_row = (MODE == RES_ADD2_RMS) ? (D2_IN + (int64_t)m * ld_d2) : nullptr;
    __nv_bfloat16* oh_row = (MODE >= RES_ADD_RMS) ? (H_OUT + (int64_t)m * ld_oh) : nullptr;
    __nv_bfloat16* on_row = N_OUT + (int64_t)m * ld_on;

    float sq = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float hn;
        if constexpr (MODE == RES_RMS_ONLY) {
            hn = res_b2f(h_row[i]);
        } else if constexpr (MODE == RES_ADD_RMS) {
            const __nv_bfloat16 s = res_f2b(__fadd_rn(res_b2f(h_row[i]), res_b2f(d1_row[i])));
            oh_row[i] = s;
            hn = res_b2f(s);
        } else {
            const __nv_bfloat16 moe_s = res_f2b(__fadd_rn(res_b2f(d1_row[i]), res_b2f(d2_row[i])));
            const __nv_bfloat16 s = res_f2b(__fadd_rn(res_b2f(h_row[i]), res_b2f(moe_s)));
            oh_row[i] = s;
            hn = res_b2f(s);
        }
        sq = __fadd_rn(sq, __fmul_rn(hn, hn));
    }

    const float inv = res_block_reduce_inv_rms(sq, H, eps);

    const __nv_bfloat16* src_row = (MODE == RES_RMS_ONLY) ? h_row : oh_row;
    for (int i = tid; i < H; i += 256) {
        const float hn = res_b2f(src_row[i]);
        float wf;
        if constexpr (W_F32) {
            wf = reinterpret_cast<const float*>(W_VOID)[i];
        } else {
            wf = res_b2f(reinterpret_cast<const __nv_bfloat16*>(W_VOID)[i]);
        }
        on_row[i] = res_f2b(__fmul_rn(wf, __fmul_rn(hn, inv)));
    }
}

template <int MODE>
void launch_residual_mode(
    const torch::Tensor& h,
    const torch::Tensor* d1,
    const torch::Tensor* d2,
    const torch::Tensor& w,
    torch::Tensor* out_h,
    torch::Tensor& out_norm,
    double eps
) {
    TORCH_CHECK(h.is_cuda() && h.dtype() == torch::kBFloat16 && h.dim() == 2 && h.stride(1) == 1,
                "h must be CUDA bf16 [M, H] with unit inner stride");
    const int M = (int)h.size(0);
    const int H = (int)h.size(1);
    TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.numel() == H &&
                (w.dtype() == torch::kBFloat16 || w.dtype() == torch::kFloat32),
                "w must be contiguous CUDA bf16/fp32 [H]");
    TORCH_CHECK(out_norm.is_cuda() && out_norm.dtype() == torch::kBFloat16 && out_norm.dim() == 2 &&
                out_norm.size(0) == M && out_norm.size(1) == H && out_norm.stride(1) == 1,
                "out_norm must be CUDA bf16 [M, H]");
    if (MODE >= RES_ADD_RMS) {
        TORCH_CHECK(d1 != nullptr && d1->is_cuda() && d1->dtype() == torch::kBFloat16 &&
                    d1->dim() == 2 && d1->size(0) == M && d1->size(1) == H && d1->stride(1) == 1,
                    "d1 must be CUDA bf16 [M, H]");
        TORCH_CHECK(out_h != nullptr && out_h->is_cuda() && out_h->dtype() == torch::kBFloat16 &&
                    out_h->dim() == 2 && out_h->size(0) == M && out_h->size(1) == H && out_h->stride(1) == 1,
                    "out_h must be CUDA bf16 [M, H]");
    }
    if (MODE == RES_ADD2_RMS) {
        TORCH_CHECK(d2 != nullptr && d2->is_cuda() && d2->dtype() == torch::kBFloat16 &&
                    d2->dim() == 2 && d2->size(0) == M && d2->size(1) == H && d2->stride(1) == 1,
                    "d2 must be CUDA bf16 [M, H]");
    }
    if (M == 0 || H == 0) return;

    const at::cuda::OptionalCUDAGuard guard(h.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();

    const auto* h_p = reinterpret_cast<const __nv_bfloat16*>(h.data_ptr<at::BFloat16>());
    const auto* d1_p = (MODE >= RES_ADD_RMS) ? reinterpret_cast<const __nv_bfloat16*>(d1->data_ptr<at::BFloat16>()) : nullptr;
    const auto* d2_p = (MODE == RES_ADD2_RMS) ? reinterpret_cast<const __nv_bfloat16*>(d2->data_ptr<at::BFloat16>()) : nullptr;
    const void* w_p = w.data_ptr();
    auto* oh_p = (MODE >= RES_ADD_RMS) ? reinterpret_cast<__nv_bfloat16*>(out_h->data_ptr<at::BFloat16>()) : nullptr;
    auto* on_p = reinterpret_cast<__nv_bfloat16*>(out_norm.data_ptr<at::BFloat16>());

    const int64_t ld_h = h.stride(0);
    const int64_t ld_d1 = (MODE >= RES_ADD_RMS) ? d1->stride(0) : 0;
    const int64_t ld_d2 = (MODE == RES_ADD2_RMS) ? d2->stride(0) : 0;
    const int64_t ld_oh = (MODE >= RES_ADD_RMS) ? out_h->stride(0) : 0;
    const int64_t ld_on = out_norm.stride(0);

    bool vec8_ok = (H % 8 == 0) && (H <= 4096) &&
                   ((reinterpret_cast<uintptr_t>(h_p) & 15) == 0) && ((ld_h & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(on_p) & 15) == 0) && ((ld_on & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(w_p) & 15) == 0);
    if (MODE >= RES_ADD_RMS) {
        vec8_ok = vec8_ok &&
                  ((reinterpret_cast<uintptr_t>(d1_p) & 15) == 0) && ((ld_d1 & 7) == 0) &&
                  ((reinterpret_cast<uintptr_t>(oh_p) & 15) == 0) && ((ld_oh & 7) == 0);
    }
    if (MODE == RES_ADD2_RMS) {
        vec8_ok = vec8_ok &&
                  ((reinterpret_cast<uintptr_t>(d2_p) & 15) == 0) && ((ld_d2 & 7) == 0);
    }

    const bool w_f32 = (w.dtype() == torch::kFloat32);
    const float eps_f = (float)eps;

    if (vec8_ok) {
        if (w_f32) {
            cascade3_residual_vec8_reg_kernel<MODE, true><<<dim3(M), dim3(256), 0, st>>>(
                h_p, d1_p, d2_p, w_p, oh_p, on_p, ld_h, ld_d1, ld_d2, ld_oh, ld_on, H, eps_f
            );
        } else {
            cascade3_residual_vec8_reg_kernel<MODE, false><<<dim3(M), dim3(256), 0, st>>>(
                h_p, d1_p, d2_p, w_p, oh_p, on_p, ld_h, ld_d1, ld_d2, ld_oh, ld_on, H, eps_f
            );
        }
    } else {
        if (w_f32) {
            cascade3_residual_scalar_kernel<MODE, true><<<dim3(M), dim3(256), 0, st>>>(
                h_p, d1_p, d2_p, w_p, oh_p, on_p, ld_h, ld_d1, ld_d2, ld_oh, ld_on, H, eps_f
            );
        } else {
            cascade3_residual_scalar_kernel<MODE, false><<<dim3(M), dim3(256), 0, st>>>(
                h_p, d1_p, d2_p, w_p, oh_p, on_p, ld_h, ld_d1, ld_d2, ld_oh, ld_on, H, eps_f
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace cascade3_res

void cascade3_rmsnorm_cuda(
    torch::Tensor h,
    torch::Tensor w,
    torch::Tensor out_norm,
    double eps
) {
    cascade3_res::launch_residual_mode<cascade3_res::RES_RMS_ONLY>(h, nullptr, nullptr, w, nullptr, out_norm, eps);
}

void cascade3_add_rms_cuda(
    torch::Tensor h,
    torch::Tensor d,
    torch::Tensor w,
    torch::Tensor out_h,
    torch::Tensor out_norm,
    double eps
) {
    cascade3_res::launch_residual_mode<cascade3_res::RES_ADD_RMS>(h, &d, nullptr, w, &out_h, out_norm, eps);
}

void cascade3_add2_rms_cuda(
    torch::Tensor h,
    torch::Tensor d_routed,
    torch::Tensor d_shared,
    torch::Tensor w,
    torch::Tensor out_h,
    torch::Tensor out_norm,
    double eps
) {
    cascade3_res::launch_residual_mode<cascade3_res::RES_ADD2_RMS>(h, &d_routed, &d_shared, w, &out_h, out_norm, eps);
}
